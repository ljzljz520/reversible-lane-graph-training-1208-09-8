// TidalNet native routing core.
//
// Build: g++ -O3 -std=c++17 -shared -fPIC -o tidalnet/_tncore.so tidalnet/native/tncore.cpp
//
// Two query entry points:
//   tn_query_td : exact time-dependent Dijkstra with per-arc legal windows.
//   tn_query    : station-pair hybrid. A precomputed shortest path inside the
//                 departure regime is used when time propagation proves the
//                 journey finishes before the next schedule boundary; otherwise
//                 it transparently falls back to exact TD-Dijkstra.
//
// The binary graph format is written by tidalnet.model.GraphData.write_binary
// and starts with magic "TNBN0001".

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <vector>

namespace {
constexpr double DAY = 86400.0;
constexpr double INF = std::numeric_limits<double>::infinity();

struct Win { double lo, hi; };
struct EdgeInfo { int u, v; double tt; std::vector<Win> w; };

double earliest_entry(const std::vector<Win>& w, double t) {
    for (const Win& k : w) {
        if (t < k.hi) {
            double s = t > k.lo ? t : k.lo;
            if (s < k.hi) return s;
        }
    }
    return INF;
}

std::string read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct TnHandle {
    int n = 0, m = 0;
    std::vector<EdgeInfo> edges;
    std::vector<int> stations;
    std::vector<int> station_idx;  // n -> station position, -1 otherwise

    // CSR adjacency (flat)
    std::vector<int> off, to, flat_eid;
    std::vector<double> flat_tt;
    std::vector<std::vector<Win>> ew;  // by edge id

    std::vector<double> bounds;  // regime boundaries
    // idx[regime][station_a][station_b] = edge-id path; idx_len its free-flow length
    std::vector<std::vector<std::vector<std::vector<int>>>> idx;
    std::vector<std::vector<std::vector<double>>> idx_len;

    // Optional pure-grid A* heuristic (v2 binary trailing hint).
    int grid_nx = 0, grid_ny = 0;
    bool astar_enabled = true;
    std::vector<int> gcx, gcy;
    double min_h_tt = INF, min_v_tt = INF;

    char err[256] = {0};
    void set_err(const std::string& s) {
        std::snprintf(err, sizeof(err), "%s", s.c_str());
    }
};

int parse_graph(TnHandle* h, const std::string& buf) {
    if (buf.size() < 8 + 12 ||
        (buf.compare(0, 8, "TNBN0001") != 0 && buf.compare(0, 8, "TNBN0002") != 0)) {
        h->set_err("bad tidalnet binary magic");
        return -1;
    }
    const char* p = buf.data() + 8;
    auto rd_i32 = [&](int& out) {
        if (p + 4 > buf.data() + buf.size()) return false;
        std::memcpy(&out, p, 4); p += 4; return true;
    };
    auto rd_f64 = [&](double& out) {
        if (p + 8 > buf.data() + buf.size()) return false;
        std::memcpy(&out, p, 8); p += 8; return true;
    };
    if (!rd_i32(h->n) || !rd_i32(h->m)) return -1;
    int s = 0;
    if (!rd_i32(s)) return -1;
    h->edges.resize(h->m);
    for (int e = 0; e < h->m; ++e) {
        EdgeInfo& ei = h->edges[e];
        int nw = 0;
        if (!rd_i32(ei.u) || !rd_i32(ei.v) || !rd_f64(ei.tt) || !rd_i32(nw)) {
            h->set_err("truncated edge record"); return -1;
        }
        ei.w.resize(nw);
        for (int k = 0; k < nw; ++k) {
            if (!rd_f64(ei.w[k].lo) || !rd_f64(ei.w[k].hi)) {
                h->set_err("truncated window"); return -1;
            }
        }
    }
    h->stations.resize(s);
    for (int i = 0; i < s; ++i) {
        if (!rd_i32(h->stations[i])) { h->set_err("truncated stations"); return -1; }
    }
    // v2 trailing grid hint (absent in v1 files): nx, ny.
    int gnx = 0, gny = 0;
    if (p + 8 <= buf.data() + buf.size()) {
        rd_i32(gnx);
        rd_i32(gny);
        h->grid_nx = gnx;
        h->grid_ny = gny;
    }
    return 0;
}

// Build the direction-aware Manhattan heuristic for a pure unit-step grid.
// Every directed arc must connect neighbouring cells (id delta +/-1 for a
// horizontal step, +/-nx for a vertical one); any irregular arc (e.g. a
// diagonal bypass) disables the heuristic so admissibility is unconditional.
void build_grid_heuristic(TnHandle* h) {
    if (h->grid_nx <= 1 || h->grid_ny <= 1) return;
    if (h->n != h->grid_nx * h->grid_ny) { h->grid_nx = 0; return; }
    for (const EdgeInfo& e : h->edges) {
        int d = std::abs(e.u - e.v);
        if (d == 1) {
            h->min_h_tt = std::min(h->min_h_tt, e.tt);
        } else if (d == h->grid_nx) {
            h->min_v_tt = std::min(h->min_v_tt, e.tt);
        } else {
            h->grid_nx = 0;  // irregular edge: heuristic unsafe
            return;
        }
    }
    if (!std::isfinite(h->min_h_tt) || !std::isfinite(h->min_v_tt)) {
        h->grid_nx = 0;
        return;
    }
    h->gcx.resize(h->n);
    h->gcy.resize(h->n);
    for (int id = 0; id < h->n; ++id) {
        h->gcx[id] = id % h->grid_nx;
        h->gcy[id] = id / h->grid_nx;
    }
}

double grid_heuristic(const TnHandle* h, int u, int dst) {
    if (h->grid_nx <= 0 || !h->astar_enabled) return 0.0;
    int dx = std::abs(h->gcx[u] - h->gcx[dst]);
    int dy = std::abs(h->gcy[u] - h->gcy[dst]);
    return (double)dx * h->min_h_tt + (double)dy * h->min_v_tt;
}

void build_csr(TnHandle* h) {
    h->off.assign(h->n + 1, 0);
    for (const EdgeInfo& e : h->edges) ++h->off[e.u + 1];
    for (int i = 1; i <= h->n; ++i) h->off[i] += h->off[i - 1];
    std::vector<int> cur = h->off;
    h->to.resize(h->m);
    h->flat_eid.resize(h->m);
    h->flat_tt.resize(h->m);
    h->ew.resize(h->m);
    for (int eid = 0; eid < h->m; ++eid) {
        const EdgeInfo& e = h->edges[eid];
        int k = cur[e.u]++;
        h->to[k] = e.v;
        h->flat_eid[k] = eid;
        h->flat_tt[k] = e.tt;
        h->ew[eid] = e.w;
    }
    h->station_idx.assign(h->n, -1);
    for (int i = 0; i < (int)h->stations.size(); ++i) {
        int sid = h->stations[i];
        if (0 <= sid && sid < h->n) h->station_idx[sid] = i;
    }
}

void build_boundaries(TnHandle* h) {
    std::vector<double> pts = {0.0, DAY};
    for (const EdgeInfo& e : h->edges)
        for (const Win& w : e.w) { pts.push_back(w.lo); pts.push_back(w.hi); }
    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end(),
                           [](double a, double b) { return std::fabs(a - b) < 1e-6; }),
              pts.end());
    h->bounds = pts;
}

bool edge_in_regime(const TnHandle* h, int eid, double blo) {
    double s = earliest_entry(h->ew[eid], blo);
    return std::isfinite(s) && std::fabs(s - blo) < 1e-6;
}

void build_index(TnHandle* h) {
    int R = (int)h->bounds.size() - 1;
    int S = (int)h->stations.size();
    h->idx.assign(R, std::vector<std::vector<std::vector<int>>>(S,
                     std::vector<std::vector<int>>(S)));
    h->idx_len.assign(R, std::vector<std::vector<double>>(S,
                          std::vector<double>(S, INF)));
    if (S == 0 || R <= 0) return;

    std::vector<double> dist(h->n);
    std::vector<int> prevN(h->n), prevE(h->n);
    using PQ = std::priority_queue<std::pair<double, int>,
                                   std::vector<std::pair<double, int>>,
                                   std::greater<std::pair<double, int>>>;
    for (int r = 0; r < R; ++r) {
        double blo = h->bounds[r];
        double bhi = h->bounds[r + 1];
        (void)bhi;
        std::vector<char> member(h->m, 0);
        for (int e = 0; e < h->m; ++e) member[e] = edge_in_regime(h, e, blo) ? 1 : 0;
        for (int a = 0; a < S; ++a) {
            int src = h->stations[a];
            std::fill(dist.begin(), dist.end(), INF);
            std::fill(prevN.begin(), prevN.end(), -1);
            std::fill(prevE.begin(), prevE.end(), -1);
            PQ pq;
            dist[src] = 0.0;
            pq.push({0.0, src});
            while (!pq.empty()) {
                auto [du, u] = pq.top(); pq.pop();
                if (du != dist[u]) continue;
                for (int k = h->off[u]; k < h->off[u + 1]; ++k) {
                    int eid = h->flat_eid[k];
                    if (!member[eid]) continue;
                    int v = h->to[k];
                    double nd = du + h->flat_tt[k];
                    if (nd < dist[v]) {
                        dist[v] = nd;
                        prevN[v] = u;
                        prevE[v] = eid;
                        pq.push({nd, v});
                    }
                }
            }
            for (int b = 0; b < S; ++b) {
                int dst = h->stations[b];
                if (!std::isfinite(dist[dst])) continue;
                std::vector<int> nodesRev, edgesRev;
                int cur = dst;
                while (cur != -1) {
                    nodesRev.push_back(cur);
                    if (cur == src) break;
                    edgesRev.push_back(prevE[cur]);
                    cur = prevN[cur];
                }
                std::reverse(edgesRev.begin(), edgesRev.end());
                h->idx[r][a][b] = std::move(edgesRev);
                h->idx_len[r][a][b] = dist[dst];
            }
        }
    }
}

struct TdScratch {
    // Reused per calling thread: avoids per-query allocation and O(n) clearing.
    std::vector<double> dist;
    std::vector<unsigned long long> tag;
    std::vector<int> prevN, prevE;
    using PQ = std::priority_queue<std::pair<double, int>,
                                   std::vector<std::pair<double, int>>,
                                   std::greater<std::pair<double, int>>>;
    PQ pq;
    unsigned long long qid = 0;
};

static thread_local TdScratch td_scratch;

struct TdProfile {
    long calls = 0;
    long settled = 0;
    long pushes = 0;
    long scans = 0;
};
static TdProfile td_prof;

// Exact time-dependent Dijkstra. Returns the earliest arrival time at dst
// (== dist when dst is settled), or INF when unreachable. Parent pointers for
// the winning search stay in td_scratch for path reconstruction.
double td_search(const TnHandle* h, int src, int dst, double t0) {
    TdScratch& sc = td_scratch;
    if ((int)sc.dist.size() < h->n) {
        sc.dist.assign(h->n, INF);
        sc.tag.assign(h->n, 0ULL);
        sc.prevN.assign(h->n, -1);
        sc.prevE.assign(h->n, -1);
    }
    if (sc.qid == ~0ULL) {
        std::fill(sc.tag.begin(), sc.tag.end(), 0ULL);
        sc.qid = 0;
    }
    ++sc.qid;
    const unsigned long long qid = sc.qid;
    while (!sc.pq.empty()) sc.pq.pop();

    ++td_prof.calls;
    const bool astar = h->grid_nx > 0 && h->astar_enabled;
    sc.dist[src] = t0;
    sc.tag[src] = qid;
    double hsrc = grid_heuristic(h, src, dst);
    sc.pq.push({t0 + hsrc, src});
    ++td_prof.pushes;
    while (!sc.pq.empty()) {
        auto [fkey, u] = sc.pq.top();
        sc.pq.pop();
        if (sc.tag[u] != qid) continue;
        double expected_f = sc.dist[u] + (astar ? grid_heuristic(h, u, dst) : 0.0);
        if (fkey != expected_f) continue;  // stale heap entry
        ++td_prof.settled;
        double now = sc.dist[u];  // earliest arrival time at u
        if (u == dst) return now;
        for (int k = h->off[u]; k < h->off[u + 1]; ++k) {
            ++td_prof.scans;
            int eid = h->flat_eid[k];
            int v = h->to[k];
            double s = earliest_entry(h->ew[eid], now);
            if (!std::isfinite(s)) continue;
            double nd = s + h->flat_tt[k];
            if (sc.tag[v] != qid || nd < sc.dist[v]) {
                sc.tag[v] = qid;
                sc.dist[v] = nd;
                sc.prevN[v] = u;
                sc.prevE[v] = eid;
                double key = nd + (astar ? grid_heuristic(h, v, dst) : 0.0);
                sc.pq.push({key, v});
                ++td_prof.pushes;
            }
        }
    }
    return INF;
}

int run_td(const TnHandle* h, int src, int dst, double t0,
           int* nodes, int capN, int* nn,
           int* edges, int capE, int* ne,
           double* entry, int capT,
           double* arrival_out, double* duration_out) {
    if (src < 0 || src >= h->n || dst < 0 || dst >= h->n) return -1;
    double arrival = td_search(h, src, dst, t0);
    if (!std::isfinite(arrival)) return 1;

    const TdScratch& sc = td_scratch;
    std::vector<int> revN, revE;
    int cur = dst;
    while (cur != -1) {
        revN.push_back(cur);
        if (cur == src) break;
        revE.push_back(sc.prevE[cur]);
        cur = sc.prevN[cur];
    }
    std::reverse(revN.begin(), revN.end());
    std::reverse(revE.begin(), revE.end());
    int npath = (int)revN.size();
    int epath = (int)revE.size();
    if (npath > capN || epath > capE || epath > capT) return -2;

    double t = t0;
    for (int i = 0; i < npath; ++i) nodes[i] = revN[i];
    for (int i = 0; i < epath; ++i) {
        int eid = revE[i];
        edges[i] = eid;
        double s = earliest_entry(h->ew[eid], t);
        entry[i] = s;
        t = s + h->edges[eid].tt;
    }
    *nn = npath;
    *ne = epath;
    *arrival_out = t;
    *duration_out = t - t0;
    return 0;
}

}  // namespace

extern "C" {

TnHandle* tn_load_bin(const char* path) {
    auto* h = new TnHandle();
    std::string buf = read_file(path);
    if (buf.empty()) { h->set_err(std::string("cannot read ") + path); delete h; return nullptr; }
    if (parse_graph(h, buf) != 0) { delete h; return nullptr; }
    build_csr(h);
    build_boundaries(h);
    build_index(h);
    build_grid_heuristic(h);
    return h;
}

void tn_free(TnHandle* h) { delete h; }

const char* tn_last_error(TnHandle* h) { return h ? h->err : "null handle"; }

int tn_set_heuristic(TnHandle* h, int enabled) {
    if (!h) return -1;
    h->astar_enabled = enabled != 0;
    return h->grid_nx > 0 ? 1 : 0;
}

void tn_td_profile_reset() { td_prof = TdProfile{}; }

void tn_td_profile_dump() {
    if (td_prof.calls == 0) { std::fprintf(stderr, "[td-profile] no calls\n"); return; }
    std::fprintf(stderr,
                 "[td-profile] calls=%ld settled_avg=%.0f pushes_avg=%.0f "
                 "scans_avg=%.0f push_per_settle=%.2f\n",
                 td_prof.calls,
                 (double)td_prof.settled / td_prof.calls,
                 (double)td_prof.pushes / td_prof.calls,
                 (double)td_prof.scans / td_prof.calls,
                 (double)td_prof.pushes / std::max(1L, td_prof.settled));
}

int tn_n_nodes(const TnHandle* h) { return h ? h->n : 0; }
int tn_n_edges(const TnHandle* h) { return h ? h->m : 0; }
int tn_n_stations(const TnHandle* h) { return h ? (int)h->stations.size() : 0; }

int tn_query_td(TnHandle* h, int src, int dst, double t0,
                int* nodes, int capN, int* nn,
                int* edges, int capE, int* ne,
                double* entry, int capT,
                double* arrival, double* duration) {
    if (!h) return -1;
    return run_td(h, src, dst, t0, nodes, capN, nn, edges, capE, ne,
                  entry, capT, arrival, duration);
}

int tn_query(TnHandle* h, int src, int dst, double t0,
             int* nodes, int capN, int* nn,
             int* edges, int capE, int* ne,
             double* entry, int capT,
             double* arrival, double* duration, int* via_index) {
    if (!h) return -1;
    *via_index = 0;
    int a = (src >= 0 && src < h->n) ? h->station_idx[src] : -1;
    int b = (dst >= 0 && dst < h->n) ? h->station_idx[dst] : -1;
    int R = (int)h->bounds.size() - 1;

    if (a >= 0 && b >= 0 && R > 0 && !h->idx.empty()) {
        int r = (int)h->bounds.size() - 2;
        for (int k = 0; k < R; ++k)
            if (h->bounds[k] <= t0 && t0 < h->bounds[k + 1]) { r = k; break; }
        const std::vector<int>& path = h->idx[r][a][b];
        if (!path.empty() || (a == b)) {
            int epath = (int)path.size();
            int npath = epath + 1;
            if (npath <= capN && epath <= capE && epath <= capT) {
                double cur = t0;
                bool ok = true;
                nodes[0] = src;
                for (int i = 0; i < epath; ++i) {
                    int eid = path[i];
                    edges[i] = eid;
                    double s = earliest_entry(h->ew[eid], cur);
                    if (!std::isfinite(s)) { ok = false; break; }
                    entry[i] = s;
                    cur = s + h->edges[eid].tt;
                    nodes[i + 1] = h->edges[eid].v;
                    if (i + 1 < epath) {
                        // sanity: consecutive edges must chain
                        if (h->edges[eid].v != h->edges[path[i + 1]].u) { ok = false; break; }
                    }
                }
                if (ok && cur <= h->bounds[r + 1] + 1e-7) {
                    *nn = npath;
                    *ne = epath;
                    *arrival = cur;
                    *duration = cur - t0;
                    *via_index = 1;
                    return 0;
                }
            }
        }
    }
    return run_td(h, src, dst, t0, nodes, capN, nn, edges, capE, ne,
                  entry, capT, arrival, duration);
}

// Compact station-pair answer for the high-throughput endpoint: same hybrid
// decision and exact TD fallback as tn_query, but no path arrays are
// materialized. Returns 0 on success (duration/arrival set), 1 unreachable,
// -1 bad handle. *via_index distinguishes the precomputed-index fast path.
int tn_fast(TnHandle* h, int src, int dst, double t0,
            double* duration_out, double* arrival_out, int* via_index) {
    if (!h || !duration_out || !arrival_out || !via_index) return -1;
    *via_index = 0;
    *duration_out = 0.0;
    *arrival_out = 0.0;
    int a = (src >= 0 && src < h->n) ? h->station_idx[src] : -1;
    int b = (dst >= 0 && dst < h->n) ? h->station_idx[dst] : -1;
    int R = (int)h->bounds.size() - 1;

    if (a >= 0 && b >= 0 && R > 0 && !h->idx.empty()) {
        int r = (int)h->bounds.size() - 2;
        for (int k = 0; k < R; ++k)
            if (h->bounds[k] <= t0 && t0 < h->bounds[k + 1]) { r = k; break; }
        const std::vector<int>& path = h->idx[r][a][b];
        if (!path.empty() || (a == b)) {
            double cur = t0;
            bool ok = true;
            for (int eid : path) {
                double s = earliest_entry(h->ew[eid], cur);
                if (!std::isfinite(s)) { ok = false; break; }
                cur = s + h->edges[eid].tt;
            }
            if (ok && cur <= h->bounds[r + 1] + 1e-7) {
                *arrival_out = cur;
                *duration_out = cur - t0;
                *via_index = 1;
                return 0;
            }
        }
    }
    double arrival = td_search(h, src, dst, t0);
    if (!std::isfinite(arrival)) return 1;
    *arrival_out = arrival;
    *duration_out = arrival - t0;
    return 0;
}

}  // extern "C"
