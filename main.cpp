#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <random>

using namespace std;
using Clock = chrono::steady_clock;

struct Coder {
    int id;
    long long skill;
    int degree;
    double score;
};

struct Result {
    long long totalSkill = 0;
    vector<int> team;
};

// Strict O(N + M) validator matching all problem constraints
bool isValidIndependentSet(int N, const vector<int>& team, const vector<vector<int>>& adj) {
    vector<bool> selected(N + 1, false);
    for (int u : team) {
        if (u < 1 || u > N || selected[u]) return false;
        selected[u] = true;
    }
    for (int u : team) {
        for (int v : adj[u]) {
            if (selected[v]) return false;
        }
    }
    return true;
}

// ------------------------------------------------------------
// 1. GREEDY HEURISTIC: score = skill / (deg + 1.5)
// ------------------------------------------------------------
Result solveGreedy(int N, const vector<long long>& skill, const vector<vector<int>>& adj,
                   const vector<int>& fixedState) {
    // fixedState: 0 = free, 1 = forced IN, -1 = forced OUT
    vector<Coder> coders;
    coders.reserve(N);
    for (int i = 1; i <= N; i++) {
        if (fixedState[i] != 0) continue;
        int deg = (int)adj[i].size();
        double heuristic = (double)skill[i] / (deg + 1.5);
        coders.push_back({i, skill[i], deg, heuristic});
    }

    sort(coders.begin(), coders.end(), [](const Coder& a, const Coder& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.degree < b.degree;
    });

    vector<bool> blocked(N + 1, false);
    Result res;

    for (int i = 1; i <= N; i++) {
        if (fixedState[i] == 1) {
            res.team.push_back(i);
            res.totalSkill += skill[i];
            blocked[i] = true;
            for (int nxt : adj[i]) blocked[nxt] = true;
        } else if (fixedState[i] == -1) {
            blocked[i] = true;
        }
    }

    for (const auto& c : coders) {
        if (blocked[c.id]) continue;
        res.team.push_back(c.id);
        res.totalSkill += c.skill;
        blocked[c.id] = true;
        for (int nxt : adj[c.id]) blocked[nxt] = true;
    }

    sort(res.team.begin(), res.team.end());
    return res;
}

// ------------------------------------------------------------
// 2. FAST (1, 1) & (1, 2)-SWAP HILL CLIMBING (Scales to N = 200,000)
// ------------------------------------------------------------
void hillClimb(int N, const vector<long long>& skill, const vector<vector<int>>& adj,
               const vector<int>& fixedState, vector<bool>& inSet,
               vector<int>& conflictCount, long long& currentSkill,
               Clock::time_point deadline) {
    auto areAdjacent = [&](int u, int v) -> bool {
        if (adj[u].size() > adj[v].size()) swap(u, v);
        return binary_search(adj[u].begin(), adj[u].end(), v);
    };

    vector<int> candidates;
    bool improved = true;

    while (improved && Clock::now() < deadline) {
        improved = false;

        // Pass A: Greedily insert any free vertex with 0 selected neighbors
        for (int u = 1; u <= N; u++) {
            if (fixedState[u] == 0 && !inSet[u] && conflictCount[u] == 0) {
                inSet[u] = true;
                currentSkill += skill[u];
                for (int w : adj[u]) conflictCount[w]++;
                improved = true;
            }
        }

        // Pass B: (1, 1) and (1, 2) neighborhood swaps
        for (int u = 1; u <= N; u++) {
            if ((u & 1023) == 0 && Clock::now() >= deadline) break;
            if (!inSet[u] || fixedState[u] == 1) continue;

            candidates.clear();
            for (int v : adj[u]) {
                if (fixedState[v] == 0 && !inSet[v] && conflictCount[v] == 1) {
                    candidates.push_back(v);
                }
            }
            if (candidates.empty()) continue;

            sort(candidates.begin(), candidates.end(), [&](int a, int b) {
                return skill[a] > skill[b];
            });
            if ((int)candidates.size() > 64) candidates.resize(64);

            long long bestGain = 0;
            int bestV1 = -1, bestV2 = -1;

            // 1-for-1 swap
            if (skill[candidates[0]] - skill[u] > bestGain) {
                bestGain = skill[candidates[0]] - skill[u];
                bestV1 = candidates[0];
            }

            // 1-for-2 swap (evict u, insert two non-adjacent neighbors v1, v2)
            for (size_t i = 0; i < candidates.size(); i++) {
                int v1 = candidates[i];
                for (size_t j = i + 1; j < candidates.size(); j++) {
                    int v2 = candidates[j];
                    long long gain = skill[v1] + skill[v2] - skill[u];
                    if (gain <= bestGain) break;
                    if (!areAdjacent(v1, v2)) {
                        bestGain = gain;
                        bestV1 = v1;
                        bestV2 = v2;
                    }
                }
            }

            if (bestGain > 0) {
                inSet[u] = false;
                currentSkill -= skill[u];
                for (int w : adj[u]) conflictCount[w]--;

                inSet[bestV1] = true;
                currentSkill += skill[bestV1];
                for (int w : adj[bestV1]) conflictCount[w]++;

                if (bestV2 != -1) {
                    inSet[bestV2] = true;
                    currentSkill += skill[bestV2];
                    for (int w : adj[bestV2]) conflictCount[w]++;
                }
                improved = true;
            }
        }
    }
}

// ------------------------------------------------------------
// 3. ANYTIME ITERATED LOCAL SEARCH (Uses full 5-minute budget)
// ------------------------------------------------------------
Result solveIteratedLocalSearch(int N, const vector<long long>& skill,
                                const vector<vector<int>>& adj,
                                const vector<int>& fixedState,
                                const Result& initRes, Clock::time_point deadline) {
    vector<bool> inSet(N + 1, false);
    vector<int> conflictCount(N + 1, 0);
    long long currentSkill = 0;

    for (int u : initRes.team) {
        inSet[u] = true;
        currentSkill += skill[u];
        for (int v : adj[u]) conflictCount[v]++;
    }

    hillClimb(N, skill, adj, fixedState, inSet, conflictCount, currentSkill, deadline);

    vector<bool> bestInSet = inSet;
    long long bestSkill = currentSkill;

    vector<int> freeNodes;
    freeNodes.reserve(N);
    for (int i = 1; i <= N; i++) {
        if (fixedState[i] == 0) freeNodes.push_back(i);
    }
    if (freeNodes.empty()) return initRes;

    mt19937_64 rng(1337);
    uniform_int_distribution<size_t> dist(0, freeNodes.size() - 1);

    // Continuously perturb & re-climb until the 5-minute deadline
    while (Clock::now() < deadline) {
        inSet = bestInSet;
        fill(conflictCount.begin(), conflictCount.end(), 0);
        currentSkill = 0;
        for (int i = 1; i <= N; i++) {
            if (inSet[i]) {
                currentSkill += skill[i];
                for (int v : adj[i]) conflictCount[v]++;
            }
        }

        // Ruin-and-recreate kick: force 1 to 4 unselected nodes into the squad
        int kicks = 1 + (rng() % 4);
        for (int k = 0; k < kicks; k++) {
            int candidate = freeNodes[dist(rng)];
            // Pick the better of 2 random draws biased toward higher skill/(deg+1.5)
            int alt = freeNodes[dist(rng)];
            double s1 = (double)skill[candidate] / (adj[candidate].size() + 1.5);
            double s2 = (double)skill[alt] / (adj[alt].size() + 1.5);
            int forceNode = (s2 > s1) ? alt : candidate;

            if (inSet[forceNode]) continue;

            for (int nb : adj[forceNode]) {
                if (inSet[nb]) {
                    inSet[nb] = false;
                    currentSkill -= skill[nb];
                    for (int w : adj[nb]) conflictCount[w]--;
                }
            }
            inSet[forceNode] = true;
            currentSkill += skill[forceNode];
            for (int w : adj[forceNode]) conflictCount[w]++;
        }

        hillClimb(N, skill, adj, fixedState, inSet, conflictCount, currentSkill, deadline);

        if (currentSkill > bestSkill) {
            bestSkill = currentSkill;
            bestInSet = inSet;
        }
    }

    Result out;
    out.totalSkill = bestSkill;
    for (int i = 1; i <= N; i++) {
        if (bestInSet[i]) out.team.push_back(i);
    }
    return out;
}

// ------------------------------------------------------------
// 4. EXACT TREE / FOREST DP (O(N) Global Optimum on Acyclic Graphs)
// ------------------------------------------------------------
bool solveTreeDP(int N, const vector<long long>& skill,
                 const vector<vector<int>>& adj, const vector<int>& fixedState,
                 Result& outRes) {
    vector<int> state(N + 1, 0); // 0 = unvisited, 1 = visiting, 2 = visited
    vector<int> parent(N + 1, 0);
    vector<int> roots;

    for (int s = 1; s <= N; s++) {
        if (fixedState[s] != 0 || state[s] != 0) continue;
        roots.push_back(s);
        state[s] = 1;
        vector<int> st = {s};
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            for (int v : adj[u]) {
                if (fixedState[v] != 0 || v == parent[u]) continue;
                if (state[v] != 0) return false; // Cycle found -> not a tree/forest
                state[v] = 1;
                parent[v] = u;
                st.push_back(v);
            }
        }
    }

    vector<int> order;
    vector<vector<int>> children(N + 1);
    for (int r : roots) {
        vector<int> st = {r};
        while (!st.empty()) {
            int u = st.back();
            st.pop_back();
            order.push_back(u);
            for (int v : adj[u]) {
                if (fixedState[v] == 0 && v != parent[u]) {
                    children[u].push_back(v);
                    st.push_back(v);
                }
            }
        }
    }

    vector<long long> dp0(N + 1, 0), dp1(N + 1, 0);
    for (int idx = (int)order.size() - 1; idx >= 0; idx--) {
        int u = order[idx];
        dp1[u] = skill[u];
        dp0[u] = 0;
        for (int v : children[u]) {
            dp1[u] += dp0[v];
            dp0[u] += max(dp0[v], dp1[v]);
        }
    }

    outRes.totalSkill = 0;
    outRes.team.clear();
    for (int i = 1; i <= N; i++) {
        if (fixedState[i] == 1) {
            outRes.team.push_back(i);
            outRes.totalSkill += skill[i];
        }
    }

    for (int r : roots) {
        vector<pair<int, bool>> st = {{r, dp1[r] > dp0[r]}};
        while (!st.empty()) {
            auto [u, take] = st.back();
            st.pop_back();
            if (take) {
                outRes.team.push_back(u);
                outRes.totalSkill += skill[u];
                for (int v : children[u]) st.push_back({v, false});
            } else {
                for (int v : children[u]) st.push_back({v, dp1[v] > dp0[v]});
            }
        }
    }

    sort(outRes.team.begin(), outRes.team.end());
    return true;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    const auto startTime = Clock::now();
    // 295-second total execution window (strictly within the 5-minute / 300s limit)
    const auto hardDeadline = startTime + chrono::seconds(295);

    int N, M;
    if (!(cin >> N >> M)) return 0;

    vector<long long> skill(N + 1);
    for (int i = 1; i <= N; i++) cin >> skill[i];

    vector<vector<int>> adj(N + 1);
    for (int i = 0; i < M; i++) {
        int u, v;
        cin >> u >> v;
        if (u >= 1 && u <= N && v >= 1 && v <= N && u != v) {
            adj[u].push_back(v);
            adj[v].push_back(u);
        }
    }

    for (int i = 1; i <= N; i++) {
        sort(adj[i].begin(), adj[i].end());
        adj[i].erase(unique(adj[i].begin(), adj[i].end()), adj[i].end());
    }

    // ------------------------------------------------------------
    // STEP 0: EXACT KERNELIZATION (Degree-0 & Pendant Leaf Reduction)
    // ------------------------------------------------------------
    // fixedState: 0 = active, 1 = provably in optimal set, -1 = excluded
    vector<int> fixedState(N + 1, 0);
    vector<int> activeDeg(N + 1, 0);
    vector<int> queueNodes;

    for (int i = 1; i <= N; i++) {
        activeDeg[i] = (int)adj[i].size();
        if (activeDeg[i] <= 1) queueNodes.push_back(i);
    }

    auto excludeNode = [&](int x) {
        if (fixedState[x] != 0) return;
        fixedState[x] = -1;
        for (int nb : adj[x]) {
            if (fixedState[nb] == 0) {
                activeDeg[nb]--;
                if (activeDeg[nb] <= 1) queueNodes.push_back(nb);
            }
        }
    };

    auto includeNode = [&](int x) {
        if (fixedState[x] != 0) return;
        fixedState[x] = 1;
        for (int nb : adj[x]) {
            excludeNode(nb);
        }
    };

    for (size_t q = 0; q < queueNodes.size(); q++) {
        int u = queueNodes[q];
        if (fixedState[u] != 0) continue;

        if (activeDeg[u] == 0) {
            // Isolated vertex: always optimal to include
            includeNode(u);
        } else if (activeDeg[u] == 1) {
            // Find the single active neighbor v
            int v = -1;
            for (int nb : adj[u]) {
                if (fixedState[nb] == 0) {
                    v = nb;
                    break;
                }
            }
            // Pendant domination rule: if leaf u has skill >= neighbor v, taking u is always optimal
            if (v != -1 && skill[u] >= skill[v]) {
                includeNode(u);
            }
        }
    }

    // 1. Greedy baseline (skill / (deg + 1.5)) on remaining active graph
    Result best = solveGreedy(N, skill, adj, fixedState);

    // 2. Exact Tree / Forest DP (if remaining active graph is acyclic -> guaranteed global optimum)
    Result treeRes;
    if (solveTreeDP(N, skill, adj, fixedState, treeRes)) {
        if (treeRes.totalSkill > best.totalSkill && isValidIndependentSet(N, treeRes.team, adj)) {
            best = treeRes;
        }
    } else {
        // 3. Anytime Iterated Local Search for full remaining budget (up to 295s)
        Result ilsRes = solveIteratedLocalSearch(N, skill, adj, fixedState, best, hardDeadline);
        if (ilsRes.totalSkill > best.totalSkill && isValidIndependentSet(N, ilsRes.team, adj)) {
            best = ilsRes;
        }
    }

    // Exact Output Format specified in PDF:
    // Line 1: Total sum of skill ratings
    // Line 2: Space-separated indices in ascending order
    cout << best.totalSkill << "\n";
    for (size_t i = 0; i < best.team.size(); i++) {
        cout << best.team[i] << (i + 1 == best.team.size() ? "" : " ");
    }
    cout << "\n";

    return 0;
}