#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace py = pybind11;

namespace {

struct Vec3 {
    double x{0.0};
    double y{0.0};
    double z{0.0};
};

struct CapsulePayload {
    Vec3 center;
    std::array<double, 9> rot{};
    double radius{0.0};
    double length{0.0};
};

inline Vec3 operator+(const Vec3& a, const Vec3& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

inline Vec3 operator-(const Vec3& a, const Vec3& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

inline Vec3 operator*(const Vec3& a, double s) {
    return {a.x * s, a.y * s, a.z * s};
}

inline double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline double norm(const Vec3& a) {
    return std::sqrt(dot(a, a));
}

inline double clamp01(double v) {
    if (v < 0.0) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

Vec3 parse_vec3(const py::handle& obj) {
    auto seq = py::reinterpret_borrow<py::sequence>(obj);
    if (seq.size() != 3) {
        throw std::runtime_error("Expected vec3 size=3");
    }
    return {seq[0].cast<double>(), seq[1].cast<double>(), seq[2].cast<double>()};
}

std::array<double, 9> parse_rot9(const py::handle& obj) {
    auto seq = py::reinterpret_borrow<py::sequence>(obj);
    if (seq.size() != 9) {
        throw std::runtime_error("Expected rot size=9");
    }
    std::array<double, 9> out{};
    for (py::ssize_t i = 0; i < 9; ++i) {
        out[static_cast<std::size_t>(i)] = seq[i].cast<double>();
    }
    return out;
}

CapsulePayload parse_capsule_payload(const py::handle& obj) {
    auto seq = py::reinterpret_borrow<py::sequence>(obj);
    if (seq.size() < 4) {
        throw std::runtime_error("Capsule payload requires (pos, rot, radius, length)");
    }
    CapsulePayload cap;
    cap.center = parse_vec3(seq[0]);
    cap.rot = parse_rot9(seq[1]);
    cap.radius = seq[2].cast<double>();
    cap.length = seq[3].cast<double>();
    return cap;
}

std::pair<Vec3, Vec3> capsule_endpoints(const CapsulePayload& cap) {
    Vec3 axis{cap.rot[2], cap.rot[5], cap.rot[8]};
    double n = norm(axis);
    if (n <= 1e-12) {
        axis = {0.0, 0.0, 1.0};
    } else {
        axis = axis * (1.0 / n);
    }
    double half_len = 0.5 * cap.length;
    Vec3 off = axis * half_len;
    return {cap.center - off, cap.center + off};
}

double segment_segment_distance(const Vec3& p1, const Vec3& q1, const Vec3& p2, const Vec3& q2) {
    const double eps = 1e-12;
    Vec3 d1 = q1 - p1;
    Vec3 d2 = q2 - p2;
    Vec3 r = p1 - p2;
    double a = dot(d1, d1);
    double e = dot(d2, d2);
    double f = dot(d2, r);

    double s = 0.0;
    double t = 0.0;

    if (a <= eps && e <= eps) {
        return norm(p1 - p2);
    }
    if (a <= eps) {
        s = 0.0;
        t = clamp01(f / e);
    } else {
        double c = dot(d1, r);
        if (e <= eps) {
            t = 0.0;
            s = clamp01(-c / a);
        } else {
            double b = dot(d1, d2);
            double denom = a * e - b * b;
            if (std::abs(denom) > eps) {
                s = clamp01((b * f - c * e) / denom);
            } else {
                s = 0.0;
            }
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = clamp01(-c / a);
            } else if (t > 1.0) {
                t = 1.0;
                s = clamp01((b - c) / a);
            }
        }
    }

    Vec3 c1 = p1 + d1 * s;
    Vec3 c2 = p2 + d2 * t;
    return norm(c1 - c2);
}

double capsule_capsule_signed_distance(const CapsulePayload& c0, const CapsulePayload& c1) {
    auto [a0, b0] = capsule_endpoints(c0);
    auto [a1, b1] = capsule_endpoints(c1);
    double centerline_dist = segment_segment_distance(a0, b0, a1, b1);
    return centerline_dist - (c0.radius + c1.radius);
}

double map_action_log(double a, double low, double high) {
    double ratio = 0.5 * (std::clamp(a, -1.0, 1.0) + 1.0);
    double lo = std::log(low);
    double hi = std::log(high);
    return std::exp(lo + ratio * (hi - lo));
}

double map_action_linear(double a, double low, double high) {
    double ratio = 0.5 * (std::clamp(a, -1.0, 1.0) + 1.0);
    return low + ratio * (high - low);
}

}  // namespace

py::dict map_action_to_default_params(py::array_t<double, py::array::c_style | py::array::forcecast> action) {
    auto arr = action.unchecked<1>();
    if (arr.shape(0) != 7) {
        throw std::runtime_error("Expected action dim=7 for default parameter mapping");
    }
    py::dict out;
    out["w_obstacle"] = map_action_log(arr(0), 1e3, 1e6);
    out["obstacle_clearance"] = map_action_linear(arr(1), 0.03, 0.20);
    out["w_track"] = map_action_log(arr(2), 1e1, 1e4);
    out["w_dctrl"] = map_action_log(arr(3), 1e-3, 1.0);
    out["ref_s_dot"] = map_action_linear(arr(4), 0.04, 0.30);
    out["horizon"] = static_cast<double>(std::llround(map_action_linear(arr(5), 4.0, 16.0)));
    out["w_orientation_terminal"] = map_action_log(arr(6), 1e-2, 1e5);
    return out;
}

py::dict map_action_to_single_arm_params(py::array_t<double, py::array::c_style | py::array::forcecast> action) {
    auto arr = action.unchecked<1>();
    if (arr.shape(0) != 5) {
        throw std::runtime_error("Expected action dim=5 for single-arm parameter mapping");
    }
    py::dict out;
    out["w_track"] = map_action_log(arr(0), 1e1, 1e4);
    out["w_dctrl"] = map_action_log(arr(1), 1e-3, 1.0);
    out["ref_s_dot"] = map_action_linear(arr(2), 0.04, 0.30);
    out["horizon"] = static_cast<double>(std::llround(map_action_linear(arr(3), 4.0, 16.0)));
    out["w_orientation_terminal"] = map_action_log(arr(4), 1e-2, 1e5);
    return out;
}

double min_capsule_distance_payloads(
    py::sequence robot2_capsules_payloads,
    py::sequence robot1_capsules_payloads,
    py::sequence ignore_pairs
) {
    std::unordered_set<std::uint64_t> ignore_set;
    ignore_set.reserve(static_cast<std::size_t>(ignore_pairs.size()) + 8);
    for (const auto& pair_obj : ignore_pairs) {
        auto pair_seq = py::reinterpret_borrow<py::sequence>(pair_obj);
        if (pair_seq.size() < 2) {
            continue;
        }
        std::uint32_t ridx = static_cast<std::uint32_t>(pair_seq[0].cast<int>());
        std::uint32_t lidx = static_cast<std::uint32_t>(pair_seq[1].cast<int>());
        std::uint64_t key = (static_cast<std::uint64_t>(ridx) << 32U) | static_cast<std::uint64_t>(lidx);
        ignore_set.insert(key);
    }

    std::vector<CapsulePayload> caps_r;
    std::vector<CapsulePayload> caps_l;
    caps_r.reserve(static_cast<std::size_t>(robot2_capsules_payloads.size()));
    caps_l.reserve(static_cast<std::size_t>(robot1_capsules_payloads.size()));

    for (const auto& obj : robot2_capsules_payloads) {
        caps_r.emplace_back(parse_capsule_payload(obj));
    }
    for (const auto& obj : robot1_capsules_payloads) {
        caps_l.emplace_back(parse_capsule_payload(obj));
    }

    if (caps_r.empty() || caps_l.empty()) {
        return std::numeric_limits<double>::infinity();
    }

    double best = std::numeric_limits<double>::infinity();
    for (std::size_t ridx = 0; ridx < caps_r.size(); ++ridx) {
        for (std::size_t lidx = 0; lidx < caps_l.size(); ++lidx) {
            std::uint64_t key = (static_cast<std::uint64_t>(ridx) << 32U) | static_cast<std::uint64_t>(lidx);
            if (ignore_set.find(key) != ignore_set.end()) {
                continue;
            }
            double d = capsule_capsule_signed_distance(caps_r[ridx], caps_l[lidx]);
            if (d < best) {
                best = d;
            }
        }
    }
    return best;
}

double joint_tracking_cost(
    py::array_t<double, py::array::c_style | py::array::forcecast> flat_u,
    py::array_t<double, py::array::c_style | py::array::forcecast> q0,
    py::array_t<double, py::array::c_style | py::array::forcecast> q_refs,
    py::array_t<double, py::array::c_style | py::array::forcecast> u_prev,
    bool has_u_prev,
    double dt,
    py::array_t<double, py::array::c_style | py::array::forcecast> q_min,
    py::array_t<double, py::array::c_style | py::array::forcecast> q_max,
    double w_track,
    double w_terminal,
    double w_ctrl,
    double w_dctrl,
    double w_dctrl_prev,
    double w_joint_limit,
    double w_obstacle,
    double obstacle_clearance,
    double w_orientation_terminal,
    py::object obstacle_distance_fn,
    py::object terminal_orientation_error_fn
) {
    auto q0_v = q0.unchecked<1>();
    auto qmin_v = q_min.unchecked<1>();
    auto qmax_v = q_max.unchecked<1>();
    auto u_prev_v = u_prev.unchecked<1>();
    auto refs_v = q_refs.unchecked<2>();
    auto uflat_v = flat_u.unchecked<1>();

    const ssize_t horizon = refs_v.shape(0);
    const ssize_t nv = refs_v.shape(1);
    if (q0_v.shape(0) != nv || qmin_v.shape(0) != nv || qmax_v.shape(0) != nv || u_prev_v.shape(0) != nv) {
        throw std::runtime_error("joint_tracking_cost: q dimension mismatch");
    }
    if (uflat_v.shape(0) != horizon * nv) {
        throw std::runtime_error("joint_tracking_cost: flat_u size mismatch");
    }

    std::vector<double> q(static_cast<std::size_t>(nv), 0.0);
    for (ssize_t j = 0; j < nv; ++j) {
        q[static_cast<std::size_t>(j)] = q0_v(j);
    }

    py::array_t<double> q_state_arr({nv});
    auto q_state = q_state_arr.mutable_unchecked<1>();

    double total = 0.0;
    if (has_u_prev) {
        double du0_prev_sq = 0.0;
        for (ssize_t j = 0; j < nv; ++j) {
            double du = uflat_v(j) - u_prev_v(j);
            du0_prev_sq += du * du;
        }
        total += w_dctrl_prev * du0_prev_sq;
    }

    std::vector<double> prev_u(static_cast<std::size_t>(nv), 0.0);
    bool have_prev_u = false;

    for (ssize_t k = 0; k < horizon; ++k) {
        const ssize_t base = k * nv;
        double track_sq = 0.0;
        double ctrl_sq = 0.0;
        double joint_vio_sq = 0.0;
        double dctrl_sq = 0.0;

        for (ssize_t j = 0; j < nv; ++j) {
            double u = uflat_v(base + j);
            q[static_cast<std::size_t>(j)] += dt * u;
            double e = q[static_cast<std::size_t>(j)] - refs_v(k, j);
            track_sq += e * e;
            ctrl_sq += u * u;

            double low_v = std::max(qmin_v(j) - q[static_cast<std::size_t>(j)], 0.0);
            double high_v = std::max(q[static_cast<std::size_t>(j)] - qmax_v(j), 0.0);
            double vio = low_v + high_v;
            joint_vio_sq += vio * vio;

            if (have_prev_u) {
                double du = u - prev_u[static_cast<std::size_t>(j)];
                dctrl_sq += du * du;
            }
            prev_u[static_cast<std::size_t>(j)] = u;
        }

        total += w_track * track_sq;
        total += w_ctrl * ctrl_sq;
        total += w_joint_limit * joint_vio_sq;
        if (have_prev_u) {
            total += w_dctrl * dctrl_sq;
        }
        have_prev_u = true;

        if (!obstacle_distance_fn.is_none() && w_obstacle > 0.0) {
            for (ssize_t j = 0; j < nv; ++j) {
                q_state(j) = q[static_cast<std::size_t>(j)];
            }
            double d = py::cast<double>(obstacle_distance_fn(q_state_arr, static_cast<int>(k + 1)));
            double clearance_err = std::max(0.0, obstacle_clearance - d);
            total += w_obstacle * clearance_err * clearance_err;
        }
    }

    double terminal_sq = 0.0;
    for (ssize_t j = 0; j < nv; ++j) {
        double e = q[static_cast<std::size_t>(j)] - refs_v(horizon - 1, j);
        terminal_sq += e * e;
        q_state(j) = q[static_cast<std::size_t>(j)];
    }
    total += w_terminal * terminal_sq;

    if (!terminal_orientation_error_fn.is_none() && w_orientation_terminal > 0.0) {
        double ang = py::cast<double>(terminal_orientation_error_fn(q_state_arr));
        total += w_orientation_terminal * ang * ang;
    }
    return total;
}

PYBIND11_MODULE(xarm6_nmpc_rl_cpp_core, m) {
    m.doc() = "C++ acceleration helpers for xarm6_nmpc_rl";

    m.def(
        "map_action_to_default_params",
        &map_action_to_default_params,
        py::arg("action"),
        "Map 7D normalized action to default NMPC parameter dictionary."
    );

    m.def(
        "map_action_to_single_arm_params",
        &map_action_to_single_arm_params,
        py::arg("action"),
        "Map 5D normalized action to single-arm NMPC parameter dictionary."
    );

    m.def(
        "min_capsule_distance_payloads",
        &min_capsule_distance_payloads,
        py::arg("robot2_capsules_payloads"),
        py::arg("robot1_capsules_payloads"),
        py::arg("ignore_pairs"),
        "Compute signed minimum capsule distance between two payload lists."
    );

    m.def(
        "joint_tracking_cost",
        &joint_tracking_cost,
        py::arg("flat_u"),
        py::arg("q0"),
        py::arg("q_refs"),
        py::arg("u_prev"),
        py::arg("has_u_prev"),
        py::arg("dt"),
        py::arg("q_min"),
        py::arg("q_max"),
        py::arg("w_track"),
        py::arg("w_terminal"),
        py::arg("w_ctrl"),
        py::arg("w_dctrl"),
        py::arg("w_dctrl_prev"),
        py::arg("w_joint_limit"),
        py::arg("w_obstacle"),
        py::arg("obstacle_clearance"),
        py::arg("w_orientation_terminal"),
        py::arg("obstacle_distance_fn") = py::none(),
        py::arg("terminal_orientation_error_fn") = py::none(),
        "Compute NMPC joint tracking cost in C++."
    );
}
