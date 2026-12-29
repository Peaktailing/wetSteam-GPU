// refdump.H -- S1 CPU 探针：把几何 / 初态 / 算子 / 矩阵 / 解后场逐级 dump
// 成裸 float64 二进制，供 GPU 侧逐元素比对。
//
// 命名约定（与 wsfv.h 一致）：
//   *.c      单元值 [nCells]（向量场 3*nCells，交错 xyz）
//   *.f      内部面值 [nInternalFaces]
//   *.b      边界面值，按 patch 顺序拼接 [nBndFaces]（向量 3*nBndFaces）
//   *.allf   全部面值 [nFaces]（内部面在前，patch 面在后）
// 矩阵：<tag>.diag [nCells] / <tag>.upper [nInt] / <tag>.lower [nInt] /
//       <tag>.source [nCells]（向量矩阵 source 3*nCells）
#ifndef REFDUMP_H
#define REFDUMP_H

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#include "fvCFD.H"
#include "wallDist.H"

namespace rd
{
    // 计数器（在主循环里维护）
    extern int rdOuter;   // 外迭代序号（1 起）
    extern int rdPCorr;   // 压力修正序号（1 起）
    extern int rdNOrth;   // 非正交修正序号（0 起）

    const std::string& dir();
    void ensureDir();

    std::string full(const std::string& name);

    void writeRaw(const std::string& path, const char* data, std::size_t nbytes);

    // 标量体场：name.c + name.b
    void dumpS(const std::string& name, const volScalarField& f);

    // 向量体场：name.c(3*) + name.b(3*)，交错 xyz
    void dumpV(const std::string& name, const volVectorField& f);

    // 面标量场：name.allf（内部面 + 全部 patch 面）
    void dumpFaceS(const std::string& name, const surfaceScalarField& f);

    // 面向量场：name.allf(3*)
    void dumpFaceV(const std::string& name, const surfaceVectorField& f);

    // 标量矩阵：<tag>.diag/.upper/.lower/.source
    void dumpScalarMatrix(const std::string& tag, const fvScalarMatrix& M);

    // 向量矩阵：source 为 3*nCells 交错 xyz
    void dumpVectorMatrix(const std::string& tag, const fvVectorMatrix& M);

    // 几何：C.c V.c Cf.allf Sf.allf magSf.allf weights.f/.b
    //       deltaCoeffs.f/.b corr.f/.b owner.allf neighbour.f patches.txt
    void dumpGeometry(const fvMesh& mesh);

    // patch 元数据：patches.txt（idx name type startFace nFaces nInternalFaces）
    void writePatches(const fvMesh& mesh);
}

#endif
