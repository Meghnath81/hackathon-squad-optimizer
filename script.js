let networkInstance = null;
let highsSolverPromise = null;
let graphGlobalData = { N: 0, skills: [], adj: [], selectedTeam: [], winningMethod: "" };

// Lazy-load HiGHS WebAssembly MILP Solver once
async function getHighsSolver() {
    if (!highsSolverPromise && typeof Module === "function") {
        highsSolverPromise = Module({
            locateFile: (file) => `https://cdn.jsdelivr.net/npm/highs@1.8.0/build/${file}`
        });
    }
    return highsSolverPromise;
}

// ------------------------------------------------------------
// STRICT VALIDATOR: Guarantees zero edge conflicts & zero duplicates
// ------------------------------------------------------------
function isValidIndependentSet(team, adj) {
    const selected = new Set();
    for (let u of team) {
        if (selected.has(u)) return false;
        selected.add(u);
    }
    for (let u of team) {
        for (let v of adj[u]) {
            if (selected.has(v)) return false;
        }
    }
    return true;
}

// ------------------------------------------------------------
// 0. EXACT KERNELIZATION (Degree-0 & Pendant Leaf Reductions)
// ------------------------------------------------------------
function applyKernelization(N, skills, adj) {
    // fixedState: 0 = active, 1 = provably in optimal set, -1 = excluded
    let fixedState = Array(N + 1).fill(0);
    let activeDeg = Array(N + 1).fill(0);
    let queue = [];

    for (let i = 1; i <= N; i++) {
        activeDeg[i] = adj[i].length;
        if (activeDeg[i] <= 1) queue.push(i);
    }

    const excludeNode = (x) => {
        if (fixedState[x] !== 0) return;
        fixedState[x] = -1;
        for (let nb of adj[x]) {
            if (fixedState[nb] === 0) {
                activeDeg[nb]--;
                if (activeDeg[nb] <= 1) queue.push(nb);
            }
        }
    };

    const includeNode = (x) => {
        if (fixedState[x] !== 0) return;
        fixedState[x] = 1;
        for (let nb of adj[x]) {
            excludeNode(nb);
        }
    };

    for (let q = 0; q < queue.length; q++) {
        let u = queue[q];
        if (fixedState[u] !== 0) continue;

        if (activeDeg[u] === 0) {
            includeNode(u);
        } else if (activeDeg[u] === 1) {
            let v = -1;
            for (let nb of adj[u]) {
                if (fixedState[nb] === 0) {
                    v = nb;
                    break;
                }
            }
            if (v !== -1 && skills[u - 1] >= skills[v - 1]) {
                includeNode(u);
            }
        }
    }

    return fixedState;
}

// ------------------------------------------------------------
// 1. GREEDY HEURISTIC: score = skill / (deg + 1.5)
// ------------------------------------------------------------
function solveGreedy(N, skills, adj, fixedState) {
    let coders = [];
    for (let i = 1; i <= N; i++) {
        if (fixedState[i] !== 0) continue;
        let degree = adj[i].length;
        let score = skills[i - 1] / (degree + 1.5);
        coders.push({ id: i, skill: skills[i - 1], score: score, degree: degree });
    }

    coders.sort((a, b) => {
        if (b.score !== a.score) return b.score - a.score;
        return a.degree - b.degree;
    });

    let blocked = Array(N + 1).fill(false);
    let team = [];
    let totalSkill = 0;

    for (let i = 1; i <= N; i++) {
        if (fixedState[i] === 1) {
            team.push(i);
            totalSkill += skills[i - 1];
            blocked[i] = true;
            for (let v of adj[i]) blocked[v] = true;
        } else if (fixedState[i] === -1) {
            blocked[i] = true;
        }
    }

    for (let coder of coders) {
        let u = coder.id;
        if (blocked[u]) continue;
        team.push(u);
        totalSkill += coder.skill;
        blocked[u] = true;
        for (let v of adj[u]) blocked[v] = true;
    }

    team.sort((a, b) => a - b);
    return { team, totalSkill };
}

// ------------------------------------------------------------
// 2. LOCAL SEARCH: Free-Add + (1, 1) & (1, 2)-Swap Hill Climbing
// ------------------------------------------------------------
function solveLocalSearch(N, skills, adj, adjSets, fixedState, initialTeam, deadlineMs) {
    let inSet = Array(N + 1).fill(false);
    let conflictCount = Array(N + 1).fill(0);
    let totalSkill = 0;

    for (let u of initialTeam) {
        if (conflictCount[u] > 0) continue;
        inSet[u] = true;
        totalSkill += skills[u - 1];
        for (let v of adj[u]) conflictCount[v]++;
    }

    let improved = true;
    while (improved && performance.now() < deadlineMs) {
        improved = false;

        // Pass A: Insert any unconstrained free vertex
        for (let u = 1; u <= N; u++) {
            if (fixedState[u] === 0 && !inSet[u] && conflictCount[u] === 0 && skills[u - 1] > 0) {
                inSet[u] = true;
                totalSkill += skills[u - 1];
                for (let w of adj[u]) conflictCount[w]++;
                improved = true;
            }
        }

        // Pass B: (1, 1) and (1, 2) neighborhood swaps
        for (let u = 1; u <= N; u++) {
            if ((u & 1023) === 0 && performance.now() >= deadlineMs) break;
            if (!inSet[u] || fixedState[u] === 1) continue;

            let candidates = [];
            for (let v of adj[u]) {
                if (fixedState[v] === 0 && !inSet[v] && conflictCount[v] === 1) {
                    candidates.push(v);
                }
            }
            if (candidates.length === 0) continue;

            candidates.sort((a, b) => skills[b - 1] - skills[a - 1]);
            let topK = candidates.slice(0, 60);

            let bestGain = 0;
            let bestAdd = [];

            // 1-for-1 swap
            if (skills[topK[0] - 1] - skills[u - 1] > bestGain) {
                bestGain = skills[topK[0] - 1] - skills[u - 1];
                bestAdd = [topK[0]];
            }

            // 1-for-2 swap (evict u, insert two non-adjacent neighbors v1, v2)
            for (let i = 0; i < topK.length; i++) {
                let v1 = topK[i];
                for (let j = i + 1; j < topK.length; j++) {
                    let v2 = topK[j];
                    let gain = skills[v1 - 1] + skills[v2 - 1] - skills[u - 1];
                    if (gain <= bestGain) break;
                    if (!adjSets[v1].has(v2)) {
                        bestGain = gain;
                        bestAdd = [v1, v2];
                    }
                }
            }

            if (bestGain > 0) {
                inSet[u] = false;
                totalSkill -= skills[u - 1];
                for (let w of adj[u]) conflictCount[w]--;

                for (let v of bestAdd) {
                    inSet[v] = true;
                    totalSkill += skills[v - 1];
                    for (let w of adj[v]) conflictCount[w]++;
                }
                improved = true;
            }
        }
    }

    let team = [];
    for (let i = 1; i <= N; i++) {
        if (inSet[i]) team.push(i);
    }
    return { team, totalSkill };
}

// ------------------------------------------------------------
// 3. EXACT DP ON TREES / FORESTS (O(N) Global Optimum)
// ------------------------------------------------------------
function solveTreeDP(N, skills, adj, fixedState) {
    let visited = Array(N + 1).fill(false);
    let parent = Array(N + 1).fill(0);
    let roots = [];

    for (let start = 1; start <= N; start++) {
        if (fixedState[start] !== 0 || visited[start]) continue;
        roots.push(start);
        visited[start] = true;
        let stack = [start];

        while (stack.length > 0) {
            let u = stack.pop();
            for (let v of adj[u]) {
                if (fixedState[v] !== 0 || v === parent[u]) continue;
                if (visited[v]) {
                    return { isTree: false, team: [], totalSkill: -1 }; // Cycle found
                }
                visited[v] = true;
                parent[v] = u;
                stack.push(v);
            }
        }
    }

    let order = [];
    let children = Array.from({ length: N + 1 }, () => []);
    for (let r of roots) {
        let s = [r];
        while (s.length > 0) {
            let u = s.pop();
            order.push(u);
            for (let v of adj[u]) {
                if (fixedState[v] === 0 && v !== parent[u]) {
                    children[u].push(v);
                    s.push(v);
                }
            }
        }
    }

    let dp0 = Array(N + 1).fill(0);
    let dp1 = Array(N + 1).fill(0);

    for (let idx = order.length - 1; idx >= 0; idx--) {
        let u = order[idx];
        dp1[u] = Math.max(0, skills[u - 1]);
        dp0[u] = 0;
        for (let v of children[u]) {
            dp1[u] += dp0[v];
            dp0[u] += Math.max(dp0[v], dp1[v]);
        }
    }

    let team = [];
    let totalSkill = 0;
    for (let i = 1; i <= N; i++) {
        if (fixedState[i] === 1) {
            team.push(i);
            totalSkill += skills[i - 1];
        }
    }

    for (let r of roots) {
        let stack = [[r, dp1[r] > dp0[r]]];
        while (stack.length > 0) {
            let [u, takeU] = stack.pop();
            if (takeU) {
                team.push(u);
                totalSkill += skills[u - 1];
                for (let v of children[u]) {
                    stack.push([v, false]);
                }
            } else {
                for (let v of children[u]) {
                    stack.push([v, dp1[v] > dp0[v]]);
                }
            }
        }
    }

    team.sort((a, b) => a - b);
    return { isTree: true, team, totalSkill };
}

// ------------------------------------------------------------
// 4. INTEGER LINEAR PROGRAMMING SOLVER (HiGHS WASM for N <= 1500)
// ------------------------------------------------------------
async function solveILP(N, skills, edges, fixedState, remainingSeconds) {
    if (edges.length === 0) {
        let team = [];
        let totalSkill = 0;
        for (let i = 1; i <= N; i++) {
            if (fixedState[i] !== -1 && skills[i - 1] > 0) {
                team.push(i);
                totalSkill += skills[i - 1];
            }
        }
        return { status: "Optimal (No Conflicts)", team, totalSkill };
    }

    const highs = await getHighsSolver();
    if (!highs || remainingSeconds <= 0.1) {
        return { status: "Unavailable", team: [], totalSkill: -1 };
    }

    let lpLines = ["Maximize"];
    let objTerms = [];
    for (let i = 1; i <= N; i++) {
        let w = fixedState[i] === -1 ? 0 : Math.max(0, skills[i - 1]);
        objTerms.push(`${w} x${i}`);
    }
    lpLines.push(" obj: " + objTerms.join(" + "));
    lpLines.push("Subject To");

    let cIdx = 0;
    for (let e of edges) {
        if (fixedState[e.from] === -1 || fixedState[e.to] === -1) continue;
        lpLines.push(` c${cIdx++}: x${e.from} + x${e.to} <= 1`);
    }

    lpLines.push("Bounds");
    for (let i = 1; i <= N; i++) {
        if (fixedState[i] === 1) lpLines.push(` x${i} = 1`);
        else if (fixedState[i] === -1) lpLines.push(` x${i} = 0`);
    }

    lpLines.push("Binary");
    let binVars = [];
    for (let i = 1; i <= N; i++) binVars.push(`x${i}`);
    lpLines.push(" " + binVars.join(" "));
    lpLines.push("End");

    try {
        const sol = highs.solve(lpLines.join("\n"), {
            time_limit: Math.max(1, remainingSeconds),
            output_flag: true
        });

        let team = [];
        let totalSkill = 0;
        if (sol && sol.Columns) {
            for (let i = 1; i <= N; i++) {
                const col = sol.Columns[`x${i}`];
                if (col && col.Primal > 0.5) {
                    team.push(i);
                    totalSkill += skills[i - 1];
                }
            }
        }

        return {
            status: sol ? sol.Status : "Unknown",
            team,
            totalSkill
        };
    } catch (e) {
        return { status: "Solver Fallback", team: [], totalSkill: -1 };
    }
}

// ------------------------------------------------------------
// 5. ANYTIME ITERATED LOCAL SEARCH (For Large Graphs N > 1500)
// ------------------------------------------------------------
async function solveIteratedLocalSearchAsync(N, skills, adj, adjSets, fixedState, initRes, deadlineMs) {
    let bestTeam = [...initRes.team];
    let bestSkill = initRes.totalSkill;

    let freeNodes = [];
    for (let i = 1; i <= N; i++) {
        if (fixedState[i] === 0 && skills[i - 1] > 0) freeNodes.push(i);
    }
    if (freeNodes.length === 0) return initRes;

    let iter = 0;
    while (performance.now() < deadlineMs) {
        iter++;
        // Yield every 8 iterations so the browser UI never freezes
        if ((iter & 7) === 0) {
            await new Promise(r => setTimeout(r, 0));
        }

        // Ruin-and-recreate perturbation: keep fixed nodes, randomly drop ~10% of free nodes,
        // and force 1-3 random high-ratio nodes into the squad
        let perturbedSet = new Set();
        for (let u of bestTeam) {
            if (fixedState[u] === 1 || Math.random() > 0.10) {
                perturbedSet.add(u);
            }
        }

        let kicks = 1 + Math.floor(Math.random() * 3);
        for (let k = 0; k < kicks; k++) {
            let a = freeNodes[Math.floor(Math.random() * freeNodes.length)];
            let b = freeNodes[Math.floor(Math.random() * freeNodes.length)];
            let sa = skills[a - 1] / (adj[a].length + 1.5);
            let sb = skills[b - 1] / (adj[b].length + 1.5);
            let forceNode = sb > sa ? b : a;

            for (let nb of adj[forceNode]) {
                perturbedSet.delete(nb);
            }
            perturbedSet.add(forceNode);
        }

        let trial = solveLocalSearch(N, skills, adj, adjSets, fixedState, Array.from(perturbedSet), deadlineMs);
        if (trial.totalSkill > bestSkill && isValidIndependentSet(trial.team, adj)) {
            bestSkill = trial.totalSkill;
            bestTeam = trial.team;
        }
    }

    bestTeam.sort((a, b) => a - b);
    return { team: bestTeam, totalSkill: bestSkill };
}

// ------------------------------------------------------------
// MASTER CONTROLLER: Runs all engines within Time Budget (<= 300s)
// ------------------------------------------------------------
async function solveGraph() {
    const solveBtn = document.getElementById("solveBtn");
    try {
        const text = document.getElementById("inputData").value.trim();
        if (!text) return;

        let budgetSec = parseInt(document.getElementById("timeLimitInput").value) || 5;
        budgetSec = Math.min(300, Math.max(1, budgetSec));
        const startTime = performance.now();
        const hardDeadline = startTime + budgetSec * 1000;

        solveBtn.disabled = true;
        solveBtn.textContent = "⏳ Optimizing across engines...";
        await new Promise(r => setTimeout(r, 20));

        // Token-based parser (handles multi-line skills & arbitrary whitespace)
        const tokens = text.split(/\s+/).map(Number);
        if (tokens.length < 2 || isNaN(tokens[0]) || isNaN(tokens[1])) {
            alert("Invalid input format. Expected N M followed by N skills and M edges.");
            return;
        }

        const N = tokens[0];
        const M = tokens[1];
        const skills = tokens.slice(2, 2 + N);

        let adjSets = Array.from({ length: N + 1 }, () => new Set());
        let ptr = 2 + N;
        for (let i = 0; i < M && ptr + 1 < tokens.length; i++, ptr += 2) {
            let u = tokens[ptr];
            let v = tokens[ptr + 1];
            if (u >= 1 && u <= N && v >= 1 && v <= N && u !== v) {
                adjSets[u].add(v);
                adjSets[v].add(u);
            }
        }

        let adj = Array.from({ length: N + 1 }, (_, i) => Array.from(adjSets[i]));
        let edges = [];
        for (let u = 1; u <= N; u++) {
            for (let v of adj[u]) {
                if (u < v) edges.push({ from: u, to: v });
            }
        }

        // Step 0: Exact Kernelization (Degree-0 & Pendant Leaf Reduction)
        const fixedState = applyKernelization(N, skills, adj);

        // Engine 1: Greedy (skill / (deg + 1.5))
        const greedyRes = solveGreedy(N, skills, adj, fixedState);

        // Engine 2: Local Search on Greedy (up to 25% of budget)
        const lsDeadline = Math.min(hardDeadline, startTime + budgetSec * 250);
        const localSearchRes = solveLocalSearch(N, skills, adj, adjSets, fixedState, greedyRes.team, lsDeadline);

        // Engine 3: Exact Tree / Forest DP (if acyclic)
        const treeRes = solveTreeDP(N, skills, adj, fixedState);

        // Engine 4: HiGHS MILP Solver (N <= 1500) OR Anytime Iterated Local Search (N > 1500)
        let advancedRes = { name: "ILP / Anytime Engine", status: "Skipped (Tree Optimum Found)", team: [], totalSkill: -1 };
        if (!treeRes.isTree) {
            if (N <= 1500) {
                const remSec = (hardDeadline - performance.now()) / 1000;
                const ilpOut = await solveILP(N, skills, edges, fixedState, remSec);
                if (ilpOut.team.length > 0 && isValidIndependentSet(ilpOut.team, adj)) {
                    const polished = solveLocalSearch(N, skills, adj, adjSets, fixedState, ilpOut.team, performance.now() + 200);
                    if (polished.totalSkill > ilpOut.totalSkill) {
                        ilpOut.team = polished.team;
                        ilpOut.totalSkill = polished.totalSkill;
                    }
                }
                advancedRes = {
                    name: "ILP Solver (HiGHS MILP)",
                    status: ilpOut.status,
                    team: ilpOut.team,
                    totalSkill: ilpOut.totalSkill
                };
            } else {
                const ilsOut = await solveIteratedLocalSearchAsync(N, skills, adj, adjSets, fixedState, localSearchRes, hardDeadline);
                advancedRes = {
                    name: "Anytime Iterated Local Search",
                    status: `Completed (${budgetSec}s budget)`,
                    team: ilsOut.team,
                    totalSkill: ilsOut.totalSkill
                };
            }
        }

        let candidates = [
            { name: "Greedy (skill / (deg + 1.5))", team: greedyRes.team, score: greedyRes.totalSkill, note: "Baseline Heuristic" },
            { name: "Greedy + (1,2)-Swap Local Search", team: localSearchRes.team, score: localSearchRes.totalSkill, note: "Neighborhood Polish" }
        ];

        if (treeRes.isTree) {
            candidates.push({ name: "Exact Tree DP", team: treeRes.team, score: treeRes.totalSkill, note: "Proven Optimal (Acyclic)" });
        } else {
            candidates.push({
                name: advancedRes.name,
                team: advancedRes.team,
                score: isValidIndependentSet(advancedRes.team, adj) ? advancedRes.totalSkill : -1,
                note: advancedRes.status
            });
        }

        let best = { name: "None", team: [], score: -1 };
        for (let c of candidates) {
            if (c.score > best.score && isValidIndependentSet(c.team, adj)) {
                best = c;
            }
        }

        const elapsedSec = ((performance.now() - startTime) / 1000).toFixed(2);
        const selectedTeam = best.team;
        graphGlobalData = { N, skills, adj, selectedTeam, winningMethod: best.name };

        const maxEdges = (N * (N - 1)) / 2;
        const density = maxEdges > 0 ? ((edges.length / maxEdges) * 100).toFixed(2) : "0.00";

        document.getElementById("outputPlaceholder").classList.add("hidden");
        const outputDiv = document.getElementById("output");
        outputDiv.classList.remove("hidden");

        const rowsHtml = candidates.map(c => {
            const isWinner = c.score === best.score && c.score >= 0;
            return `
                <tr class="${isWinner ? 'winner-row' : ''}">
                    <td>${c.name}</td>
                    <td>${c.note}</td>
                    <td><strong>${c.score >= 0 ? '★ ' + c.score.toLocaleString() : 'N/A'}</strong></td>
                </tr>
            `;
        }).join("");

        outputDiv.innerHTML = `
            <div class="metrics-grid">
                <div class="metric-card highlight">
                    <div class="metric-label">Best Valid Total Skill (${best.name})</div>
                    <div class="metric-value" style="color: #10b981;">★ ${best.score.toLocaleString()}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Selected Roster Size</div>
                    <div class="metric-value">${selectedTeam.length} <span style="font-size:0.85rem; color:var(--text-muted)">/ ${N}</span></div>
                </div>
                <div class="metric-card">
                    <div class="metric-label">Solve Time / Density</div>
                    <div class="metric-value">${elapsedSec}s <span style="font-size:0.85rem; color:var(--text-muted)">(${density}%)</span></div>
                </div>
            </div>

            <table class="strategy-table">
                <thead>
                    <tr>
                        <th>Optimization Engine</th>
                        <th>Status / Guarantee</th>
                        <th>Total Skill</th>
                    </tr>
                </thead>
                <tbody>${rowsHtml}</tbody>
            </table>

            <div style="margin-top: 12px;">
                <div class="metric-label" style="margin-bottom:4px;">Winning Squad Roster</div>
                <div class="team-list-box">${selectedTeam.join(", ")}</div>
            </div>
        `;

        if (N <= 2000) {
            renderVisNetwork(N, edges, selectedTeam);
        } else {
            document.getElementById("network").innerHTML = `
                <div class="placeholder-text" style="padding-top: 220px;">
                    Graph topology canvas skipped for N = ${N.toLocaleString()} (rendered for N ≤ 2,000 to keep browser responsive).
                </div>
            `;
        }
    } catch (err) {
        console.error(err);
        alert("Optimization error: " + err.message);
    } finally {
        solveBtn.disabled = false;
        solveBtn.textContent = "Run Multi-Strategy Optimization";
    }
}

function renderVisNetwork(N, edges, selectedTeam) {
    const selectedSet = new Set(selectedTeam);
    let nodes = [];
    for (let i = 1; i <= N; i++) {
        let isSelected = selectedSet.has(i);
        nodes.push({
            id: i,
            label: `Coder ${i}`,
            color: { background: isSelected ? '#10b981' : '#ef4444', border: isSelected ? '#047857' : '#991b1b' },
            font: { color: '#ffffff' },
            shape: "dot",
            size: isSelected ? 25 : 18
        });
    }

    const data = {
        nodes: new vis.DataSet(nodes),
        edges: new vis.DataSet(edges.map(e => ({ from: e.from, to: e.to, color: '#334155' })))
    };

    const options = {
        interaction: { hover: true, zoomView: true, dragView: true },
        physics: {
            enabled: true,
            barnesHut: { gravitationalConstant: -2000, centralGravity: 0.2, springLength: 100, damping: 0.15 },
            stabilization: { enabled: true, iterations: 600 }
        },
        nodes: { font: { face: 'Inter', size: 12 } }
    };

    const container = document.getElementById("network");
    networkInstance = new vis.Network(container, data, options);

    networkInstance.on("click", function (params) {
        if (params.nodes.length > 0) {
            inspectNode(params.nodes[0]);
        }
    });
}

function inspectNode(nodeId) {
    if (!graphGlobalData.N) return;

    const id = parseInt(nodeId);
    const skill = graphGlobalData.skills[id - 1];
    const connections = graphGlobalData.adj[id] || [];
    const degree = connections.length;
    const score = (skill / (degree + 1.5)).toFixed(2);
    const isSelected = graphGlobalData.selectedTeam.includes(id);

    document.getElementById("inspectorDefault").classList.add("hidden");
    const content = document.getElementById("inspectorContent");
    content.classList.remove("hidden");

    content.innerHTML = `
        <div class="inspector-card">
            <div class="inspector-row"><span>Coder Index:</span><strong style="color:#38bdf8;"># ${id}</strong></div>
            <div class="inspector-row"><span>Roster Status:</span><span class="badge ${isSelected ? 'in' : 'out'}">${isSelected ? 'ACCEPTED' : 'EXCLUDED'}</span></div>
            <div class="inspector-row"><span>Base Skill Score:</span><strong>★ ${skill}</strong></div>
            <div class="inspector-row"><span>Direct Rivalries:</span><strong>${degree}</strong></div>
            <div class="inspector-row"><span>Greedy Heuristic:</span><strong style="color:#a78bfa;">${score}</strong></div>
            <div class="inspector-row" style="flex-direction:column; gap:6px; border-bottom:none; margin-top:10px;">
                <span style="font-size:0.8rem; color:var(--text-muted);">Direct Conflict Nodes:</span>
                <div style="font-family:var(--font-mono); font-size:0.85rem; background:#040711; padding:6px; border-radius:4px; max-height:60px; overflow-y:auto;">
                    ${degree > 0 ? connections.sort((a, b) => a - b).join(", ") : 'None (Isolated Element)'}
                </div>
            </div>
        </div>
    `;
}

function searchNode() {
    const val = parseInt(document.getElementById("nodeSearchInput").value);
    if (!networkInstance || isNaN(val) || val < 1 || val > graphGlobalData.N) {
        alert("Please specify a valid operational Coder ID currently within graph limits.");
        return;
    }

    inspectNode(val);
    networkInstance.selectNodes([val]);
    networkInstance.focus(val, {
        scale: 1.25,
        animation: { duration: 400, easingFunction: 'easeInOutQuad' }
    });
}