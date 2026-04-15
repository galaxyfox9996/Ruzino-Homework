#include <spdlog/spdlog.h>

#include <Eigen/Sparse>
#include <cmath>

#include "GCore/Components/MeshComponent.h"
#include "GCore/util_openmesh_bind.h"
#include "geom_node_base.h"

/*
** @brief HW5_Tutte参数化
**
** 本文件包含两个节点，其主要功能是将网格的边界映射到一个平面上的
** 凸闭曲线（圆形或正方形），为后续的拉普拉斯方程求解和网格参数化
** 任务做准备。
**
** 本节点实现的关键在于熟练使用半边数据结构，
** 用于识别和修改网格的边界。
**
** 任务概述：
** - 两个执行函数（node_map_boundary_to_square_exec，
**   node_map_boundary_to_circle_exec）需要更新，以正确地将
**   网格边界映射到正方形或圆形。
**   这包括识别边界边、将边界顶点均匀分布到目标形状边界上，
**   并保证内部顶点位置保持不变。
** - 重点是使用半边数据结构高效遍历和修改网格边界。
*/

NODE_DEF_OPEN_SCOPE

/*
** HW5_TODO：将网格边界映射到圆形的节点
*/

NODE_DECLARATION_FUNCTION(hw5_circle_boundary_mapping)
{
    // 输入1：带边界的原始3D网格
    b.add_input<Geometry>("Input");

    // 输出1：处理后的3D网格，其边界被映射为正方形（这里其实是圆），
    // 内部顶点保持不变
    b.add_output<Geometry>("Output");
}

NODE_EXECUTION_FUNCTION(hw5_circle_boundary_mapping)
{
    spdlog::info("[boundary_map] enter node");
    // 从参数中获取输入
    auto input = params.get_input<Geometry>("Input");

    // （待更新）如果没有输入则不处理该节点
    if (!input.get_component<MeshComponent>()) {
        throw std::runtime_error("Boundary Mapping: Need Geometry Input.");
    }
    // throw std::runtime_error("Not implemented");

    /* ----------------------------- 预处理 -------------------------------
    ** 为输入网格创建半边结构（使用OpenMesh）。
    ** 半边数据结构在几何处理中非常常用，
    ** 方便遍历和修改网格元素。
    */
    auto halfedge_mesh = operand_to_openmesh(&input);

    spdlog::info(
        "[boundary_map] n_vertices = {}, n_faces = {}, n_edges = {}",
        halfedge_mesh->n_vertices(),
        halfedge_mesh->n_faces(),
        halfedge_mesh->n_edges());
    /* ----------- [HW5_TODO] 任务2.1：边界映射（到圆）
     *------------
     ** 本任务需要将网格边界映射到一个圆形，
     ** 同时保证内部顶点不受影响。
     ** 该步骤对于后续参数化非常关键。
     **
     ** 算法伪代码：
     ** ------------------------------------------------------------------------
     ** 1. 使用半边结构识别网格的边界环（loop）
     **
     ** 2. 计算边界环的总长度，以确定顶点间距
     **
     ** 3. 按顺序将每个边界顶点映射到圆周上，
     **    保持均匀分布
     **
     ** 4. 内部顶点保持不变
     **
     ** 注意：如何在圆上均匀分布点？
     **
     ** 注意：最好将边界归一化到 [0,1]x[0,1] 的单位圆，
     ** 用于纹理映射
     */
    OpenMesh::SmartHalfedgeHandle start_he;
    bool found_boundary = false;
    for (auto he : halfedge_mesh->halfedges()) {
        if (he.is_boundary()) {
            start_he = he;
            found_boundary = true;
            break;
        }
    }
    if (!found_boundary) {
        throw std::runtime_error("No boundary found in the mesh.");
    }

    spdlog::info("[boundary_map] found boundary start");

    std::vector<OpenMesh::VertexHandle> boundary_vertices;
    std::vector<float> edge_lengths;
    float total_length = 0.0f;
    auto cur_he = start_he;
    do {
        // 1. 获取当前半边的 起点
        auto from_v = cur_he.from();
        // 2. 获取当前半边的 终点
        auto to_v = cur_he.to();
        // 3. 把起点加入「边界点数组」
        boundary_vertices.push_back(from_v);
        // 4. 获取起点的 3D 坐标
        auto p0 = halfedge_mesh->point(from_v);
        // 5. 获取终点的 3D 坐标
        auto p1 = halfedge_mesh->point(to_v);
        // 6. 计算两点之间的长度（边的长度）
        float len = (p1 - p0).norm();
        // 7. 把边长度存入数组
        edge_lengths.push_back(len);
        // 8. 累加到总长度
        total_length += len;
        // 9. 切换到下一条半边（继续沿着边界走）
        auto next_he = cur_he.next();

        // 找下一条“仍然在边界上的 halfedge”
        while (!next_he.is_boundary()) {
            next_he = next_he.opp().next();
        }

        cur_he = next_he;
    } while (cur_he != start_he);

    spdlog::info(
        "[boundary_map] boundary_vertices.size = {}", boundary_vertices.size());
    spdlog::info("[boundary_map] total_length = {}", total_length);

    if (total_length <= 1e-8f || boundary_vertices.empty()) {
        throw std::runtime_error("Boundary is too small or empty.");
    }

    // 计算每个边界顶点在圆上的位置
    float accumulated_length = 0.0f;
    const float PI = 3.14159265358979323846f;
    for (size_t i = 0; i < boundary_vertices.size(); ++i) {
        float t = accumulated_length / total_length;  // 归一化到 [0,1]
        float angle = t * 2.0f * PI;                  // 映射到
        float x =
            0.5f + 0.5f * std::cos(angle);  // 圆心在 (0.5,0.5)，半径为 0.5
        float y = 0.5f + 0.5f * std::sin(angle);
        // 更新边界顶点位置
        halfedge_mesh->set_point(
            boundary_vertices[i], OpenMesh::Vec3f(x, y, 0.0f));
        // 累加长度
        accumulated_length += edge_lengths[i];
    }
    for (auto vh : halfedge_mesh->vertices()) {
        auto p = halfedge_mesh->point(vh);
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) ||
            !std::isfinite(p[2])) {
            spdlog::error(
                "[boundary_map] invalid point at vid={} : ({}, {}, {})",
                vh.idx(),
                p[0],
                p[1],
                p[2]);
            throw std::runtime_error("boundary_map produced NaN/Inf");
        }
    }
    spdlog::info("[boundary_map] point validation passed");

    /* ----------------------------- 后处理 ------------------------------
    ** 将半边结构转换回Geometry格式作为输出
    */
    auto geometry = openmesh_to_operand(halfedge_mesh.get());

    // 设置节点输出

    spdlog::info("[boundary_map] output geometry ready");

    params.set_output("Output", std::move(*geometry));
    return true;
}

/*
** HW5_TODO：将网格边界映射到正方形的节点
*/

NODE_DECLARATION_FUNCTION(hw5_square_boundary_mapping)
{
    // 输入1：带边界的原始3D网格
    b.add_input<Geometry>("Input");

    // 输出1：处理后的3D网格，其边界被映射为正方形，
    // 内部顶点保持不变
    b.add_output<Geometry>("Output");
}

NODE_EXECUTION_FUNCTION(hw5_square_boundary_mapping)
{
    // 获取输入
    auto input = params.get_input<Geometry>("Input");

    // （待更新）如果输入中没有mesh则不处理
    if (!input.get_component<MeshComponent>()) {
        throw std::runtime_error("Input does not contain a mesh");
    }
    // throw std::runtime_error("Not implemented");

    /* ----------------------------- 预处理 -------------------------------
    ** 为输入网格创建半边结构
    */
    auto halfedge_mesh = operand_to_openmesh(&input);

    /* ----------- [HW5_TODO] 任务2.2：边界映射（到正方形）
     *------------
     ** 本任务需要将网格边界映射到正方形，
     ** 同时保证内部顶点不受影响。
     **
     ** 算法伪代码：
     ** ------------------------------------------------------------------------
     ** （略）
     **
     ** 注意：是否可以在映射后保留正方形的四个角点？
     **
     ** 注意：建议归一化到 [0,1]x[0,1]，
     ** 用于纹理映射
     */
    // 1. 找到一个边界半边作为起点
    OpenMesh::SmartHalfedgeHandle start_he;
    bool found_boundary = false;
    for (auto he : halfedge_mesh->halfedges()) {
        if (he.is_boundary()) {
            start_he = he;
            found_boundary = true;
            break;
        }
    }
    if (!found_boundary) {
        throw std::runtime_error("Mesh has no boundary.");
    }

    // 2. 按顺序遍历整个边界环，记录边界顶点，并计算总边界长度
    std::vector<OpenMesh::VertexHandle> boundary_vertices;
    std::vector<float> edge_lengths;
    float total_length = 0.0f;

    auto cur_he = start_he;
    do {
        auto from_v = cur_he.from();
        auto to_v = cur_he.to();

        boundary_vertices.push_back(from_v);

        auto p0 = halfedge_mesh->point(from_v);
        auto p1 = halfedge_mesh->point(to_v);
        float len = (p1 - p0).norm();

        edge_lengths.push_back(len);
        total_length += len;

        auto next_he = cur_he.next();

        // 找下一条“仍然在边界上的 halfedge”
        while (!next_he.is_boundary()) {
            next_he = next_he.opp().next();
        }

        cur_he = next_he;
    } while (cur_he != start_he);

    if (boundary_vertices.empty() || total_length <= 1e-8f) {
        throw std::runtime_error("Invalid boundary loop.");
    }

    float accumulated_length = 0.0f;
    for (size_t i = 0; i < boundary_vertices.size(); ++i) {
        float t = accumulated_length / total_length;
        float s = 4.0f * t;  // 映射到 [0,4]
        float x, y;

        if (s < 1.0f) {
            x = s;
            y = 0.0f;
        }
        else if (s < 2.0f) {
            x = 1.0f;
            y = s - 1.0f;
        }
        else if (s < 3.0f) {
            x = 3.0f - s;
            y = 1.0f;
        }
        else {
            x = 0.0f;
            y = 4.0f - s;
        }

        halfedge_mesh->set_point(
            boundary_vertices[i], OpenMesh::Vec3f(x, y, 0.0f));
        accumulated_length += edge_lengths[i];
    }
    /* ----------------------------- 后处理 ------------------------------
    ** 将半边结构转换回Geometry格式作为输出
    */
    auto geometry = openmesh_to_operand(halfedge_mesh.get());

    // 设置输出
    params.set_output("Output", std::move(*geometry));
    return true;
}

NODE_DECLARATION_UI(boundary_mapping);
NODE_DEF_CLOSE_SCOPE