# -*- coding: utf-8 -*-
"""
调用预训练的机器学习模型和数据凸包，实现混合造表的造表程序（并行版）
机器学习模型：5输入，2输出
PDF表格文件：采用Fluent格式，归一化方差缩放至0.25

@author: zhanggh
"""

import yaml
import pickle
import time
import numpy as np
from scipy import interpolate
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.spatial import ConvexHull
from scipy.interpolate import Rbf

import sys
# 添加自定义的package路径
sys.path.append(r'E:\zhanggh\科研\04-FGM\00_Code_Data\00_python\myFunction')
import myFunction.calPDF as calPDF
import myFunction.tableEdit as tableEdit
import myFunction.myClass.readPDF as readPDF
import myFunction.calConditionalPara as condPara
import myFunction.ml_train as myML
import myFunction.hullFunc as hullFunc


def integrate_block(start_i, end_i, Z_param_, varZ_param_, PV_param_, varPV_param_,
                    gridPoints, hZ_, hC_, scalar_ZC, gridScalar, model):
    results = []
    for i in range(start_i, end_i):
        for j in range(len(varZ_param_)):
            for k in range(len(PV_param_)):
                for m in range(len(varPV_param_)):
                    Z_ = Z_param_[i]
                    varZ_ = 4 * varZ_param_[j]
                    PV_ = PV_param_[k]
                    varPV_ = 4 * varPV_param_[m]

                    PDF_Z = calPDF.func(Z_, varZ_, gridPoints)
                    intPDFZ = np.trapz(PDF_Z.T, hZ_.T)

                    intScalarC = np.zeros(gridPoints)

                    # ============================================================================
                    #                            conditional beta
                    # ============================================================================
                    if varZ_ == 0.0 or Z_ == 0 or Z_ == 1:
                        PDF_C0 = calPDF.func(PV_, varPV_, gridPoints)
                        PDF_C = np.tile(PDF_C0, (1, gridPoints))
                    elif varPV_ == 0.0 or PV_ == 0 or PV_ == 1:
                        PDF_C0 = calPDF.func(PV_, varPV_, gridPoints)
                        PDF_C = np.tile(PDF_C0, (1, gridPoints))
                    else:
                        condC_, condvarC_ = condPara.general_model(Z_, PV_, varZ_, varPV_, hZ_, model)
                        PDF_C = calPDF.func2(condC_, condvarC_, gridPoints)
                    # ============================================================================
                    #                            conditional beta
                    # ============================================================================

                    intPDFC = np.trapz(PDF_C.T, hC_.T)
                    # 非 0 非 nan
                    indices = np.where((intPDFC != 0) & (~np.isnan(intPDFC)))[0]
                    if indices.size != 0:
                        intScalarC[indices] = np.trapz(PDF_C[:, indices].T * gridScalar[:, indices].T, hC_.T) / intPDFC[
                            indices]
                    # intPDFC = 0，意味着方差=0，delta分布，直接插值得到 intScalarC
                    indices = np.where(intPDFC == 0)[0]
                    if indices.size != 0:
                        grid1, grid2 = np.meshgrid(hZ_[indices], PV_)  # PV_: conditional mean
                        intScalarC[indices] = interpolate.griddata(scalar_ZC[:, 1:3], scalar_ZC[:, 0],
                                                                   (grid1, grid2), method='linear')
                    # intPDFC = nan，意味着方差最大，C在0-1反复跳跃
                    indices = np.where(np.isnan(intPDFC))[0]
                    if indices.size != 0:
                        # C=0处的值
                        grid01, grid02 = np.meshgrid(hZ_[indices], 0)
                        temp0 = interpolate.griddata(scalar_ZC[:, 1:3], scalar_ZC[:, 0], (grid01, grid02),
                                                     method='linear')
                        # C=1处的值
                        grid11, grid12 = np.meshgrid(hZ_[indices], 1)
                        temp1 = interpolate.griddata(scalar_ZC[:, 1:3], scalar_ZC[:, 0], (grid11, grid12),
                                                     method='linear')
                        intScalarC[indices] = temp0 * (1 - PV_) + temp1 * PV_

                    intScalarC = intScalarC.reshape([gridPoints, 1])

                    # 注意 k 和 m 的顺序
                    if intPDFZ == 0:
                        # 方差为0，delta函数
                        funcTemp = interpolate.interp1d(hZ_.ravel(), intScalarC.ravel(),
                                                        kind='linear')  # ravel(), 转为(n,)格式
                        result = funcTemp(Z_)
                    elif np.isnan(intPDFZ):
                        # 方差为最大，双delta函数
                        result = intScalarC[0] * (1 - Z_) + intScalarC[-1] * Z_
                    else:
                        result = np.trapz(PDF_Z.T * intScalarC.T, hZ_.T) / intPDFZ

                    results.append((k, m, j, i, result))
    return results


def pdfAverage(scalar_ZC, Z_param_, PV_param_, varZ_param_, varPV_param_, model):
    # ndarray在reshape的时候，从最内层维度（第4个参数）开始循环
    # 为了符合Fluent PDF的循环顺序，四个参数设置如下
    # 该顺序和后续程序中的循环不同！
    scalarTable = np.zeros((len(PV_param_),
                            len(varPV_param_),
                            len(varZ_param_),
                            len(Z_param_)))

    # 不采用自适应网格，否则在循环中插值，影响结果
    gridPoints = 501
    hZ_ = np.linspace(0, 1, gridPoints)
    hZ_ = hZ_.reshape([gridPoints, 1])
    hC_ = np.linspace(0, 1, gridPoints)
    hC_ = hC_.reshape([gridPoints, 1])
    gridZ, gridC = np.meshgrid(hZ_, hC_)
    gridScalar = interpolate.griddata(scalar_ZC[:, 1:3], scalar_ZC[:, 0], (gridZ, gridC), method='linear')

    # 任务分段
    num_splits = 8
    split_size = len(Z_param_) // num_splits
    tasks = []
    with ProcessPoolExecutor(max_workers=num_splits) as executor:
        for start_i in range(0, len(Z_param_), split_size):
            end_i = min(start_i + split_size, len(Z_param_))
            tasks.append(
                executor.submit(integrate_block, start_i, end_i, Z_param_, varZ_param_, PV_param_, varPV_param_,
                                gridPoints, hZ_, hC_, scalar_ZC, gridScalar, model))
        for task in as_completed(tasks):
            results = task.result()
            for k, m, j, i, result in results:
                scalarTable[k, m, j, i] = result

    return scalarTable


def func(PDFinfo, scalarName, model):
    start_time1 = time.time()
    # PDF文件信息
    Zlist = np.tile(np.array(PDFinfo.Z_), (PDFinfo.numC_, 1))  # 向量，tile是当做行向量处理的，不是(n,1)
    Zlist = Zlist.T.reshape([PDFinfo.numC_ * PDFinfo.numZ_, 1])
    Clist = np.tile(np.array(PDFinfo.C_), (PDFinfo.numZ_, 1))  # 向量，tile是当做行向量处理的，不是(n,1)
    Clist = Clist.reshape([PDFinfo.numC_ * PDFinfo.numZ_, 1])
    startLine = PDFinfo.findStartLineOfScalar(scalarName)
    scalar = PDFinfo.getLaminarDataFromTable(startLine)
    # 密度仍然是Reynolds Average，所以对其倒数求Favre Average
    if scalarName == 'rho':
        scalar = 1 / scalar

    # 表格信息，Fluent中的varZ_和varPV_是normalization后的，并且缩放到0.25
    Z_param_ = PDFinfo.Z_
    PV_param_ = PDFinfo.C_
    varZ_param_ = PDFinfo.Zvar_
    varPV_param_ = PDFinfo.Cvar_

    # 积分
    scalar_ZC = np.concatenate((scalar, Zlist, Clist), axis=1)
    scalarTable = pdfAverage(scalar_ZC, Z_param_, PV_param_, varZ_param_, varPV_param_, model)
    scalarTable = scalarTable.reshape([-1, 1], order='C')
    if scalarName == 'rho':
        scalarTable = 1 / scalarTable
    tableEdit.replaceTableInPDF(PDFname, startLine, scalarTable)

    end_time1 = time.time()
    print("PDF文件中" + scalarName + "表格已更新，耗时: {:.2f}秒".format(end_time1 - start_time1))


def func_mix(hull, scalarName, betaPDF, condPDF, mixPDF):
    startTime = time.time()
    # 读取表格点
    tablePoints = betaPDF.getTablePoints()
    # 以下点是四维表格边界
    BoundaryPoints = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 1, 1],
                        [0, 1, 0, 0], [0, 1, 0, 1], [0, 1, 1, 0], [0, 1, 1, 1],
                        [1, 0, 0, 0], [1, 0, 0, 1], [1, 0, 1, 0], [1, 0, 1, 1],
                        [1, 1, 0, 0], [1, 1, 0, 1], [1, 1, 1, 0], [1, 1, 1, 1]])
    hullTable = ConvexHull(BoundaryPoints)

    # 计算点到凸包的距离
    dist2hullTable = hullFunc.dist2Hull_inside(tablePoints, hullTable)
    outside = ~hullFunc.isInHull(tablePoints, hull)
    indices = np.where(outside)[0]
    dist2hull = np.zeros(len(tablePoints))
    dist2hull[indices], _ = hullFunc.dist2Hull_outside(tablePoints[indices,:], hull)

    start = betaPDF.findStartLineOfScalar(scalarName)
    table1 = betaPDF.getTableData(start)
    table2 = condPDF.getTableData(start)

    # 径向基函数 RBF 插值
    table = np.zeros(len(tablePoints))
    for i in range(len(tablePoints)):
        rbf = Rbf([0,dist2hullTable[i]+dist2hull[i]], [table1[i], table2[i]], function='gaussian', epsilon=0.2)
        table[i] = rbf(dist2hullTable[i])

    # 保存
    tableEdit.replaceTableInPDF(mixPDF.filename_, start, table)
    print(f"标量{scalarName}的表格已混合，耗时{time.time() - startTime:.2f}秒")
    return 0


if __name__ == "__main__":
    # 读取参数（以yaml形式）
    with open('config.yaml', encoding='utf-8') as file:
        config = yaml.safe_load(file)

    # 机器学习模型
    pklFile = config.get('modelpkl')
    if 'DNN' in pklFile:
        model = myML.BoundedUDNet.load(pklFile)
    else:
        model = myML.BoundedRegressor.load(pklFile)

    # pdf文件名
    PDFname = config.get('condPDFname')
    PDFinfo = readPDF.infoPDF(PDFname)
    # 对每个标量进行造表
    scalarNames = config.get('scalarNames')
    for iName in scalarNames:
        func(PDFinfo, iName, model)

    #=====================================================
    #                        Mix部分
    #=====================================================

    PDFname = config.get('betaPDFname')
    betaPDF = readPDF.infoPDF(PDFname)
    # condPDF就是PDFinfo
    PDFname = config.get('mixPDFname')
    mixPDF = readPDF.infoPDF(PDFname)

    # 随机森林训练数据的4D范围
    pklName = config.get('hullpkl')
    with open(pklName, 'rb') as f_Hull:
        hull = pickle.load(f_Hull)

    # scalarNames已经读取
    for iName in scalarNames:
        func_mix(hull, iName, betaPDF, PDFinfo, mixPDF)
