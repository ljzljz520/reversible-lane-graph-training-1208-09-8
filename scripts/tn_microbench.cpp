// Standalone micro-benchmark for the tidal time-dependent router core.
// Build: g++ -O3 -std=c++17 -o /tmp/tn_microbench scripts/tn_microbench.cpp
// Purpose: measure TD-Dijkstra latency/throughput on a 400k-directed-edge grid.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <functional>
#include <queue>
#include <random>
#include <vector>

using namespace std;

static const double DAY = 86400.0;
static const double TFLIP = 27000.0; // 07:30:00

struct Win { double lo, hi; };
struct Edge { int u, v; double tt; vector<Win> w; };

struct Graph {
    int n = 0;
    vector<Edge> edges;
    vector<int> off, to;
    vector<double> ett;
    vector<vector<Win>> ew; // indexed by edge id
    vector<int> eid_of_flat;
};

static double earliest_entry(const vector<Win>& w, double t) {
    for (const Win& k : w) {
        if (t < k.hi) {
            double s = max(t, k.lo);
            if (s < k.hi) return s;
        }
    }
    return INFINITY;
}

struct QueryResult { int status; double arrival; long settled; int pathlen; };

// Timestamp-labeled TD Dijkstra. FIFO: F_e(t)=earliest_entry(e,t)+tt is nondecreasing.
static QueryResult td_query(const Graph& g, int src, int dst, double t0,
                            vector<double>& dist, vector<int>& tag, int& qid,
                            vector<int>& prevN, vector<int>& prevE, vector<double>& entryOut) {
    ++qid;
    priority_queue<pair<double,int>, vector<pair<double,int>>, greater<pair<double,int>>> pq;
    dist[src] = t0; tag[src] = qid; prevN[src] = -1; prevE[src] = -1;
    pq.push({t0, src});
    long settled = 0;
    while (!pq.empty()) {
        auto [d, u] = pq.top(); pq.pop();
        if (tag[u] != qid || d != dist[u]) continue;
        ++settled;
        if (u == dst) break;
        for (int k = g.off[u]; k < g.off[u+1]; ++k) {
            int e = g.eid_of_flat[k];
            int v = g.to[k];
            double s = earliest_entry(g.ew[e], d);
            if (!isfinite(s)) continue;
            double nd = s + g.ett[e];
            if (tag[v] != qid || nd < dist[v]) {
                tag[v] = qid; dist[v] = nd; prevN[v] = u; prevE[v] = e;
                pq.push({nd, v});
            }
        }
    }
    if (tag[dst] != qid) return {1, INFINITY, settled, 0};
    // reconstruct + recompute per-edge entry times
    vector<int> nodes, es;
    int cur = dst;
    while (cur != -1) { nodes.push_back(cur); if (cur == src) break; cur = prevN[cur]; }
    reverse(nodes.begin(), nodes.end());
    double t = t0;
    entryOut.clear();
    for (size_t i = 0; i + 1 < nodes.size(); ++i) {
        int u = nodes[i], v = nodes[i+1];
        int e = prevE[v];
        double s = earliest_entry(g.ew[e], t);
        entryOut.push_back(s);
        t = s + g.ett[e];
    }
    return {0, dist[dst], settled, (int)es.size() + (int)nodes.size() - 1};
}

int main() {
    const int NX = 402, NY = 250;
    const int n = NX * NY;
    Graph g; g.n = n;
    auto id = [&](int i, int j) { return j * NX + i; };
    auto hsh = [](long x) { uint64_t z = (uint64_t)x * 0x9e3779b97f4a7c15ULL; z ^= z >> 30; z *= 0xbf58476d1ce4e5b9ULL; z ^= z >> 27; z *= 0x94d049bb133111ebULL; z ^= z >> 31; return (z >> 32) / 4294967296.0; };

    vector<int> tidalCol = {40, 110, 180, 250, 320, 380};
    vector<int> tidalRow = {40, 100, 160, 220};
    auto isTidalCol = [&](int i){ for (int c: tidalCol) if (c==i) return true; return false; };
    auto isTidalRow = [&](int j){ for (int r: tidalRow) if (r==j) return true; return false; };

    auto addEdge = [&](int u, int v, double tt, bool tidal, bool dir0) {
        int eid = (int)g.edges.size();
        Edge e; e.u=u; e.v=v; e.tt=tt;
        if (tidal) {
            if (dir0) e.w = {{0.0, TFLIP}};
            else e.w = {{TFLIP, DAY}};
        } else {
            e.w = {{0.0, DAY}};
        }
        g.edges.push_back(move(e));
    };

    for (int j = 0; j < NY; ++j) {
        for (int i = 0; i < NX; ++i) {
            int u = id(i,j);
            // horizontal arcs (right/left)
            if (i+1 < NX) {
                bool tidal = isTidalRow(j);
                double base = tidal ? 6.25 : 8.3; // 100m / speed
                double ttR = base * (0.85 + 0.3*hsh(u*7+1));
                double ttL = base * (0.85 + 0.3*hsh(u*7+2));
                addEdge(u, id(i+1,j), ttR, tidal, true);   // right = dir0 (pre-flip)
                addEdge(id(i+1,j), u, ttL, tidal, false);  // left = dir1 (post-flip)
            }
            // vertical arcs (up/down)
            if (j+1 < NY) {
                bool tidal = isTidalCol(i);
                double base = tidal ? 6.25 : 10.0;
                double ttU = base * (0.85 + 0.3*hsh(u*7+3));
                double ttD = base * (0.85 + 0.3*hsh(u*7+4));
                addEdge(u, id(i,j+1), ttU, tidal, true);   // up = dir0
                addEdge(id(i,j+1), u, ttD, tidal, false);  // down = dir1
            }
        }
    }
    int m = (int)g.edges.size();
    // build CSR
    vector<int> deg(n,0);
    for (auto& e : g.edges) deg[e.u]++;
    g.off.assign(n+1,0);
    for (int i=0;i<n;++i) g.off[i+1]=g.off[i]+deg[i];
    vector<int> cur=g.off;
    g.to.resize(m); g.ett.resize(m); g.eid_of_flat.resize(m); g.ew.resize(m);
    for (int eid=0;eid<m;++eid) {
        int u=g.edges[eid].u; int k=cur[u]++;
        g.to[k]=g.edges[eid].v; g.ett[k]=g.edges[eid].tt; g.eid_of_flat[k]=eid;
        g.ew[eid]=move(g.edges[eid].w);
    }
    printf("graph: nodes=%d directed_edges=%d\n", n, m);

    // stations: 7 x 4 grid of hubs
    vector<int> stations;
    for (int r : {0, 83, 166, 249}) for (int c : {0, 67, 134, 201, 268, 335, 401}) stations.push_back(id(c,r));
    int S = (int)stations.size();
    printf("stations=%d ordered_pairs=%d\n", S, S*S);

    mt19937_64 rng(12345);
    uniform_int_distribution<int> sd(0,S-1);
    uniform_real_distribution<double> td(-1,1);
    const int Q = 5000;
    vector<double> lat; lat.reserve(Q);
    long sumSettled=0, maxSettled=0; int unreach=0;
    vector<double> dist(n); vector<int> tag(n,0), prevN(n), prevE(n); int qid=0;
    vector<double> entries;
    auto t0all = chrono::steady_clock::now();
    for (int q=0;q<Q;++q) {
        int a=sd(rng), b=sd(rng); while(b==a) b=sd(rng);
        double dep;
        if (q % 2 == 0) dep = TFLIP - 7200 + (td(rng)*0.5+0.5)*6900;   // before
        else           dep = TFLIP + 300 + (td(rng)*0.5+0.5)*6900;     // after
        auto tA=chrono::steady_clock::now();
        auto res=td_query(g, stations[a], stations[b], dep, dist,tag,qid,prevN,prevE,entries);
        auto tB=chrono::steady_clock::now();
        double us = chrono::duration<double,micro>(tB-tA).count();
        lat.push_back(us/1000.0); // ms
        sumSettled += res.settled; maxSettled=max(maxSettled,(long)res.settled);
        if (res.status!=0) ++unreach;
    }
    auto t1all=chrono::steady_clock::now();
    double wall = chrono::duration<double>(t1all-t0all).count();
    sort(lat.begin(), lat.end());
    auto pct=[&](double p){ return lat[(size_t)(p*(lat.size()-1))]; };
    printf("Q=%d wall=%.3fs throughput=%.0f qps (1 thread)\n", Q, wall, Q/wall);
    printf("latency ms: p50=%.4f p95=%.4f p99=%.4f max=%.4f\n", pct(.5),pct(.95),pct(.99),lat.back());
    printf("settled avg=%.0f max=%ld unreachable=%d\n", sumSettled/Q, maxSettled, unreach);

    // regime-split p95
    vector<double> lb, la;
    // rerun to collect per-regime latencies (deterministic same sequence)
    qid=0;
    for (int q=0;q<Q;++q) {
        int a=sd(rng), b=sd(rng); while(b==a) b=sd(rng);
        double dep;
        if (q % 2 == 0) dep = TFLIP - 7200 + (td(rng)*0.5+0.5)*6900;
        else           dep = TFLIP + 300 + (td(rng)*0.5+0.5)*6900;
        auto tA=chrono::steady_clock::now();
        auto res=td_query(g, stations[a], stations[b], dep, dist,tag,qid,prevN,prevE,entries);
        auto tB=chrono::steady_clock::now();
        double ms = chrono::duration<double,micro>(tB-tA).count()/1000.0;
        (q%2==0?lb:la).push_back(ms);
    }
    sort(lb.begin(),lb.end()); sort(la.begin(),la.end());
    printf("BEFORE p95=%.4f max=%.4f | AFTER p95=%.4f max=%.4f\n",
           lb[(size_t).95*(lb.size()-1)], lb.back(),
           la[(size_t).95*(la.size()-1)], la.back());
    return 0;
}
