#include <time.h>

#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#include <cmath>

// #include "GCore/Components/MeshOperand.h"
#include <pxr/usd/usdGeom/mesh.h>
#include <spdlog/spdlog.h>

#include <Eigen/Core>
#include <Eigen/Eigen>
#include <algorithm>
#include <cfloat>
#include <cstdlib>
#include <unordered_set>
#include <vector>

#include "GCore/Components.h"
#include "GCore/Components/MeshComponent.h"
#include "GCore/GOP.h"
#include "GCore/util_openmesh_bind.h"
#include "geom_node_base.h"
#include "nodes/core/def/node_def.hpp"

/*
** @brief HW4_Tutte参数化
**
** 本文件展示了一个“节点（node）”的基本框架，
** 节点从左侧接收输入，并输出特定变量供后续节点使用。
**
** - 第一个函数 node_declare 用于设置节点的输入和输出变量
** - 第二个函数 node_exec 是节点的执行部分，需要实现核心功能
**
** 你的任务是在指定位置补全逻辑，
** 尤其是在 node_exec 函数中实现关键算法
*/

NODE_DEF_OPEN_SCOPE

enum class ParamWeightType { Uniform, Cotangent, Floater };

NODE_DECLARATION_FUNCTION(hw5_param)
{
    // 输入1：带边界的原始3D网格
    b.add_input<Geometry>("Input");
    b.add_input<Geometry>("Original Mesh");

    /*
    ** 注意：如果需要，可以添加更多输入或输出。
    ** 例如在某些情况下：
    ** - 需要额外的网格信息
    ** - 或其他参数来辅助计算
    **
    ** 注意输入/输出名称不能重复
    **
    ** 示例：
    ** 添加一个Geometry输入：
    **     b.add_input<Geometry>("Input");
    **
    ** 或者添加一个数值缓冲区：
    **     b.add_input<float1Buffer>("Weights");
    */

    // 输出1：固定边界的极小曲面
    b.add_output<Geometry>("Uniform");
    b.add_output<Geometry>("Cotangent");
    b.add_output<Geometry>("Floater");
}

double cot(const OpenMesh::Vec3f& a, const OpenMesh::Vec3f& b);
double compute_weight_cotangent(
    decltype(*operand_to_openmesh(nullptr))& mesh,
    OpenMesh::VertexHandle vi,
    OpenMesh::VertexHandle vj,
    const std::vector<OpenMesh::Vec3f>& original_pos);

double compute_weight_floater(
    decltype(*operand_to_openmesh(nullptr))& mesh,
    OpenMesh::VertexHandle vi,
    OpenMesh::VertexHandle vj,
    const std::vector<OpenMesh::Vec3f>& original_pos);

double angle_between(const OpenMesh::Vec3f& a, const OpenMesh::Vec3f& b);

double compute_weight(
    decltype(*operand_to_openmesh(nullptr))& mesh,
    OpenMesh::VertexHandle vi,
    OpenMesh::VertexHandle vj,
    ParamWeightType type,
    const std::vector<OpenMesh::Vec3f>& original_pos)
{
    switch (type) {
        case ParamWeightType::Uniform: return 1.0;
        case ParamWeightType::Cotangent:
            return compute_weight_cotangent(mesh, vi, vj, original_pos);
        case ParamWeightType::Floater:
            return compute_weight_floater(mesh, vi, vj, original_pos);
        default: return 1.0;
    }
}

static Geometry solve_param(
    Geometry input,
    const std::vector<OpenMesh::Vec3f>& original_pos,
    ParamWeightType type)
{
    auto halfedge_mesh = operand_to_openmesh(&input);
    auto& mesh = *halfedge_mesh;

    spdlog::info("[solve_param] start");
    spdlog::info("[solve_param] n_vertices = {}", mesh.n_vertices());

    int n = mesh.n_vertices();

    std::vector<bool> is_boundary(n, false);
    std::vector<int> inner_id(n, -1);

    int inner_count = 0;
    for (auto vh : mesh.vertices()) {
        int vid = vh.idx();
        if (mesh.is_boundary(vh)) {
            is_boundary[vid] = true;
        }
        else {
            inner_id[vid] = inner_count++;
        }
    }

    int boundary_count = 0;
    for (bool b : is_boundary)
        if (b)
            boundary_count++;

    spdlog::info("[solve_param] boundary_count = {}", boundary_count);
    spdlog::info("[solve_param] inner_count = {}", inner_count);

    if (inner_count == 0) {
        spdlog::warn("[solve_param] no inner vertices");
    }

    // 构建拉普拉斯矩阵
    std::vector<Eigen::Triplet<double>> triplets;
    Eigen::VectorXd bx(inner_count), by(inner_count), bz(inner_count);
    bx.setZero();
    by.setZero();
    bz.setZero();

    for (auto vh : mesh.vertices()) {
        int vid = vh.idx();
        if (is_boundary[vid]) {
            continue;
        }
        int row = inner_id[vid];
        double diag = 0.0;
        for (auto vv_it = mesh.vv_iter(vh); vv_it.is_valid(); ++vv_it) {
            auto vj = *vv_it;
            int nid = vj.idx();
            // 权重计算
            double w = compute_weight(mesh, vh, vj, type, original_pos);
            if (w < 1e-12) {
                continue;
            }
            diag += w;
            if (!is_boundary[nid]) {
                int col = inner_id[nid];
                triplets.emplace_back(row, col, -w);
            }
            else {
                auto p = mesh.point(vj);
                bx(row) += w * p[0];
                by(row) += w * p[1];
                bz(row) += w * p[2];
            }
        }
        triplets.emplace_back(row, row, diag);
    }

    Eigen::SparseMatrix<double> A(inner_count, inner_count);
    A.setFromTriplets(triplets.begin(), triplets.end());

    spdlog::info("[solve_param] triplets.size = {}", triplets.size());
    spdlog::info(
        "[solve_param] A.rows = {}, A.cols = {}, A.nonZeros = {}",
        A.rows(),
        A.cols(),
        A.nonZeros());

    spdlog::info("[solve_param] inner_count = {}", inner_count);

    for (int k = 0; k < A.outerSize(); ++k) {
        double diag_found = 0.0;
        bool has_diag = false;

        for (Eigen::SparseMatrix<double>::InnerIterator it(A, k); it; ++it) {
            if (it.row() == it.col()) {
                has_diag = true;
                diag_found = it.value();
                break;
            }
        }

        if (!has_diag || diag_found <= 1e-12) {
            spdlog::error(
                "[solve_param] bad diagonal at col {}, diag = {}",
                k,
                diag_found);
        }
    }

    Eigen::VectorXd x, y, z;

    if (type == ParamWeightType::Floater) {
        spdlog::info("[solve_param] using SparseLU for Floater");

        Eigen::SparseLU<Eigen::SparseMatrix<double>> solver;

        spdlog::info("[solve_param] SparseLU.compute(A) begin");
        solver.compute(A);
        if (solver.info() != Eigen::Success) {
            spdlog::error("[solve_param] SparseLU.compute(A) failed");
            throw std::runtime_error(
                "Failed to factorize Floater linear system.");
        }
        spdlog::info("[solve_param] SparseLU.compute(A) success");

        x = solver.solve(bx);
        if (solver.info() != Eigen::Success) {
            spdlog::error("[solve_param] SparseLU solve x failed");
            throw std::runtime_error("Failed to solve Floater x.");
        }

        y = solver.solve(by);
        if (solver.info() != Eigen::Success) {
            spdlog::error("[solve_param] SparseLU solve y failed");
            throw std::runtime_error("Failed to solve Floater y.");
        }

        z = solver.solve(bz);
        if (solver.info() != Eigen::Success) {
            spdlog::error("[solve_param] SparseLU solve z failed");
            throw std::runtime_error("Failed to solve Floater z.");
        }
    }
    else {
        spdlog::info("[solve_param] using SimplicialLLT");

        Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> solver;

        spdlog::info("[solve_param] LLT.compute(A) begin");
        solver.compute(A);
        if (solver.info() != Eigen::Success) {
            spdlog::error("[solve_param] LLT.compute(A) failed");
            throw std::runtime_error("Failed to factorize the linear system.");
        }
        spdlog::info("[solve_param] LLT.compute(A) success");

        x = solver.solve(bx);
        if (solver.info() != Eigen::Success) {
            spdlog::error("[solve_param] LLT solve x failed");
            throw std::runtime_error("Failed to solve x.");
        }

        y = solver.solve(by);
        if (solver.info() != Eigen::Success) {
            spdlog::error("[solve_param] LLT solve y failed");
            throw std::runtime_error("Failed to solve y.");
        }

        z = solver.solve(bz);
        if (solver.info() != Eigen::Success) {
            spdlog::error("[solve_param] LLT solve z failed");
            throw std::runtime_error("Failed to solve z.");
        }
    }

    // 更新网格顶点位置
    for (auto vh : mesh.vertices()) {
        int vid = vh.idx();
        if (is_boundary[vid]) {
            continue;
        }
        int row = inner_id[vid];
        mesh.set_point(vh, OpenMesh::Vec3f(x(row), y(row), z(row)));
    }

    for (auto vh : mesh.vertices()) {
        auto p = mesh.point(vh);
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) ||
            !std::isfinite(p[2])) {
            spdlog::error(
                "[solve_param] invalid solved point at vid={} : ({}, {}, {})",
                vh.idx(),
                p[0],
                p[1],
                p[2]);
            throw std::runtime_error("solve_param produced NaN/Inf");
        }
    }
    spdlog::info("[solve_param] point validation passed");

    auto geometry = openmesh_to_operand(halfedge_mesh.get());
    return std::move(*geometry);
}

double compute_weight_cotangent(
    decltype(*operand_to_openmesh(nullptr))& mesh,
    OpenMesh::VertexHandle vi,
    OpenMesh::VertexHandle vj,
    const std::vector<OpenMesh::Vec3f>& original_pos)
{
    // w_ij = cot(alpha_ij) + cot(beta_ij)
    double w = 0.0;
    auto h = mesh.find_halfedge(vi, vj);
    if (!h.is_valid()) {
        return 0.0;
    }
    if (!mesh.is_boundary(h)) {
        auto vk = mesh.to_vertex_handle(mesh.next_halfedge_handle(h));
        auto pl = original_pos[vi.idx()];
        auto pr = original_pos[vj.idx()];
        auto pk = original_pos[vk.idx()];
        w += cot(pl - pk, pr - pk);
    }

    auto h_opp = mesh.opposite_halfedge_handle(h);
    if (!mesh.is_boundary(h_opp)) {
        auto vl = mesh.to_vertex_handle(mesh.next_halfedge_handle(h_opp));
        auto pl = original_pos[vi.idx()];
        auto pr = original_pos[vj.idx()];
        auto pl_opp = original_pos[vl.idx()];
        w += cot(pl - pl_opp, pr - pl_opp);
    }

    return w;
}

double cot(const OpenMesh::Vec3f& a, const OpenMesh::Vec3f& b)
{
    double dot = OpenMesh::dot(a, b);
    double cross = OpenMesh::cross(a, b).norm();
    if (cross < 1e-12) {
        return 0.0;
    }
    return dot / cross;
}

double angle_between(const OpenMesh::Vec3f& a, const OpenMesh::Vec3f& b)
{
    double na = a.norm();
    double nb = b.norm();
    if (na < 1e-12 || nb < 1e-12)
        return 0.0;

    double c = OpenMesh::dot(a, b) / (na * nb);
    c = std::max(-1.0, std::min(1.0, c));
    return std::acos(c);
}

double compute_weight_floater(
    decltype(*operand_to_openmesh(nullptr))& mesh,
    OpenMesh::VertexHandle vi,
    OpenMesh::VertexHandle vj,
    const std::vector<OpenMesh::Vec3f>& original_pos)
{
    std::vector<OpenMesh::VertexHandle> nbrs;
    for (auto vv_it = mesh.vv_iter(vi); vv_it.is_valid(); ++vv_it) {
        nbrs.push_back(*vv_it);
    }

    int d = (int)nbrs.size();
    if (d < 3)
        return 0.0;

    int k = -1;
    for (int i = 0; i < d; ++i) {
        if (nbrs[i] == vj) {
            k = i;
            break;
        }
    }
    if (k < 0)
        return 0.0;

    int k_prev = (k - 1 + d) % d;
    int k_next = (k + 1) % d;

    OpenMesh::Vec3f pi = original_pos[vi.idx()];
    OpenMesh::Vec3f pj = original_pos[vj.idx()];
    OpenMesh::Vec3f pprev = original_pos[nbrs[k_prev].idx()];
    OpenMesh::Vec3f pnext = original_pos[nbrs[k_next].idx()];

    OpenMesh::Vec3f vj0 = pj - pi;
    OpenMesh::Vec3f vprev = pprev - pi;
    OpenMesh::Vec3f vnext = pnext - pi;

    double len = vj0.norm();
    if (len < 1e-12)
        return 0.0;

    double alpha = angle_between(vprev, vj0);
    double beta = angle_between(vj0, vnext);

    double ta = std::tan(alpha * 0.5);
    double tb = std::tan(beta * 0.5);

    double w = (ta + tb) / len;

    if (!std::isfinite(w) || w < 0.0)
        return 0.0;
    return w;
}

NODE_EXECUTION_FUNCTION(hw5_param)
{
    // 从参数中获取输入
    auto input = params.get_input<Geometry>("Input");
    auto original = params.get_input<Geometry>("Original Mesh");

    // 如果没有输入，则不执行该节点
    if (!input.get_component<MeshComponent>() ||
        !original.get_component<MeshComponent>()) {
        throw std::runtime_error("Minimal Surface: Need Geometry Input.");
        return false;
    }

    auto halfedge_mesh = operand_to_openmesh(&input);
    auto original_mesh = operand_to_openmesh(&original);

    auto& mesh = *original_mesh;

    std::vector<OpenMesh::Vec3f> original_pos(mesh.n_vertices());

    for (auto vh : mesh.vertices()) {
        original_pos[vh.idx()] = mesh.point(vh);
    }

    auto uniform = solve_param(input, original_pos, ParamWeightType::Uniform);
    auto cotan = solve_param(input, original_pos, ParamWeightType::Cotangent);
    auto floater = solve_param(input, original_pos, ParamWeightType::Floater);

    // 设置节点输出
    params.set_output("Uniform", std::move(uniform));
    params.set_output("Cotangent", std::move(cotan));
    params.set_output("Floater", std::move(floater));
    return true;
}

NODE_DECLARATION_UI(hw5_param);
NODE_DEF_CLOSE_SCOPE