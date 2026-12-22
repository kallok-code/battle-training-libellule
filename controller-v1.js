// Libellule ECO / Aurelia Duir — battle.training controller v1 (Armor, rules s3.0.1)
// Improvements over the starter: BFS pathfinding over passable terrain (buildings/water/rock/ruins),
// objective garrisoning, focus fire on the weakest visible contact, stop-to-shoot accuracy,
// ammo check (no fire:ammo refusals), friendly-fire line check, resupply trip when dry.

const FP = 65536;
const FULL = 4096;

let rules, map, side, mySpawn, hill = null;
const mem = new Map(); // per-unit memory: path, pathFor, lastPathTick, goalKey

function dist(ax, ay, bx, by) { return Math.hypot(bx - ax, by - ay); }
function angleTo(ax, ay, bx, by) { return Math.round((Math.atan2(by - ay, bx - ax) / (2 * Math.PI)) * FULL) & (FULL - 1); }
function angDiff(a, b) { let d = (b - a) & (FULL - 1); return d > FULL / 2 ? d - FULL : d; }
function ti(v) { return Math.floor(v / FP); }

function passableTile(tx, ty) {
  if (tx < 0 || ty < 0 || tx >= map.width || ty >= map.height) return false;
  return (rules.terrainSpeed[map.terrain[ty * map.width + tx]] ?? 0) > 0;
}

// BFS 4-connected over passable tiles; returns array of [tx,ty] from start to goal (or null)
function bfs(sx, sy, gx, gy) {
  if (sx === gx && sy === gy) return [[gx, gy]];
  if (!passableTile(gx, gy)) {
    // find nearest passable tile to the goal (radius 4)
    let best = null, bd = Infinity;
    for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) {
      const x = gx + dx, y = gy + dy;
      if (!passableTile(x, y)) continue;
      const d = dx * dx + dy * dy; if (d < bd) { bd = d; best = [x, y]; }
    }
    if (!best) return null;
    [gx, gy] = best;
  }
  const W = map.width, H = map.height;
  const prev = new Int32Array(W * H).fill(-1);
  const q = new Int32Array(W * H); let qh = 0, qt = 0;
  const s = sy * W + sx, g = gy * W + gx;
  q[qt++] = s; prev[s] = s;
  const dirs = [[1, 0], [-1, 0], [0, 1], [0, -1]];
  while (qh < qt) {
    const cur = q[qh++];
    if (cur === g) break;
    const cx = cur % W, cy = (cur - cx) / W;
    for (const [dx, dy] of dirs) {
      const nx = cx + dx, ny = cy + dy;
      if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
      const ni = ny * W + nx;
      if (prev[ni] !== -1) continue;
      if (!passableTile(nx, ny)) continue;
      prev[ni] = cur; q[qt++] = ni;
    }
  }
  if (prev[g] === -1) return null;
  const path = [];
  let cur = g;
  while (cur !== s) { const cx = cur % W; path.push([cx, (cur - cx) / W]); cur = prev[cur]; }
  path.push([sx, sy]); path.reverse();
  return path;
}

function pointSegDist(px, py, ax, ay, bx, by) {
  const vx = bx - ax, vy = by - ay, wx = px - ax, wy = py - ay;
  const L2 = vx * vx + vy * vy;
  let t = L2 > 0 ? (wx * vx + wy * vy) / L2 : 0;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(px - (ax + t * vx), py - (ay + t * vy));
}

function friendlyInLine(o, u, tx, ty) {
  for (const f of o.units) {
    if (!f.alive || f.id === u.id) continue;
    // only ground hulls block shells; any friendly unit line-cross is a risk
    if (pointSegDist(f.x, f.y, u.x, u.y, tx, ty) < 1.6 * FP) return true;
  }
  return false;
}

function buildPlan(o, alive) {
  // Plan: hill (weight>=3) gets the MBTs; scouts hold the flanks. If no hill, MBTs split on the flanks.
  const objs = o.objectives || [];
  const plan = new Map();
  if (!objs.length) { for (const u of alive) plan.set(u.id, hill); return plan; }
  let hi = -1, hiW = 0;
  for (let i = 0; i < objs.length; i++) if (objs[i].weight > hiW) { hiW = objs[i].weight; hi = i; }
  const hasHill = hiW >= 3;
  const flanks = objs.map((ob, i) => i).filter(i => i !== hi || !hasHill);
  // rank flanks: contested first, then not owned, then weight, then near
  const flankScore = (i) => (objs[i].state === "contested" ? 100 : 0) + (objs[i].owner === side ? 0 : (objs[i].owner ? 40 : 70)) + objs[i].weight;
  flanks.sort((a, b) => flankScore(b) - flankScore(a));
  const usedFlanks = new Set();
  const scoutUnits = alive.filter(u => u.kind === "scout" || u.kind === "drone");
  const heavyUnits = alive.filter(u => !(u.kind === "scout" || u.kind === "drone"));
  const centre = (ob) => [ob.x, ob.y];
  for (const u of heavyUnits) {
    if (hasHill) plan.set(u.id, centre(objs[hi]));
    else {
      const f = flanks.find(i => !usedFlanks.has(i)) ?? flanks[0];
      if (f !== undefined) { usedFlanks.add(f); plan.set(u.id, centre(objs[f])); }
    }
  }
  for (const u of scoutUnits) {
    // a scout inside a held/contested flank stays there
    let stay = null;
    for (const i of flanks) {
      const ob = objs[i];
      if (dist(u.x, u.y, ob.x, ob.y) <= (ob.radius + FP * 1.5) && (ob.owner === side || ob.state === "contested")) { stay = i; break; }
    }
    if (stay !== null) { usedFlanks.add(stay); plan.set(u.id, centre(objs[stay])); continue; }
    const f = flanks.find(i => !usedFlanks.has(i));
    if (f !== undefined) { usedFlanks.add(f); plan.set(u.id, centre(objs[f])); }
    else if (hasHill) plan.set(u.id, centre(objs[hi]));
    else plan.set(u.id, centre(objs[flanks[0]] ?? objs[0]));
  }
  return plan;
}

function chooseTarget(o, u, spec) {
  let best = null, bs = Infinity;
  const maxR = spec.gun && spec.gun.maxRange ? spec.gun.maxRange : 0;
  for (const c of o.contacts) {
    const seen = Array.isArray(c.seenBy) ? c.seenBy.includes(u.id) : true;
    if (!seen) continue;
    const d = dist(u.x, u.y, c.x, c.y);
    let s = d / FP + 60 * ((c.hpFrac ?? 32768) / 65536);
    if (u.kind === "mbt" && (c.kind === "mbt" || c.kind === "artillery" || c.kind === "missile")) s -= 25;
    if (maxR && d > maxR * 1.05) s += 400; // out of range: low priority
    if (s < bs) { bs = s; best = c; }
  }
  return best;
}

globalThis.controller = {
  draft(h) {
    const d = h.draft;
    if (!d) return undefined;
    const pick = ["mbt", "mbt", "scout", "scout"];
    const cost = pick.reduce((c, k) => c + (d.costs[k] ?? 99), 0);
    if (cost <= d.budget && pick.every(k => d.roster.includes(k))) return pick;
    const alt = ["mbt", "mbt", "mbt"];
    const c2 = alt.reduce((c, k) => c + (d.costs[k] ?? 99), 0);
    return c2 <= d.budget && alt.every(k => d.roster.includes(k)) ? alt : undefined;
  },

  hello(h) {
    rules = h.rules; map = h.map; side = h.side;
    hill = [Math.floor(map.width / 2) * FP + FP / 2, Math.floor(map.height / 2) * FP + FP / 2];
    mySpawn = map.spawns && map.spawns[side] ? map.spawns[side] : [ti(hill[0]), ti(hill[1])];
    mem.clear();
  },

  tick(o) {
    const orders = [];
    const units = o.units.filter(u => u.alive);
    const plan = buildPlan(o, units);

    for (const u of units) {
      const spec = rules.units[u.kind];
      const gun = spec.gun || { mode: "none" };
      const order = { id: u.id };
      let m = mem.get(u.id);
      if (!m) { m = { path: null, goalKey: null, pathTick: -999 }; mem.set(u.id, m); }

      const target = chooseTarget(o, u, spec);
      const distT = target ? dist(u.x, u.y, target.x, target.y) : Infinity;
      const inRange = !!target && gun.mode !== "none" && distT <= gun.maxRange && distT >= (gun.minRange || 0);

      // --- goal (from the squad plan) ---
      let goalPt = plan.get(u.id) || hill;
      let holdFire = false;

      // resupply when out of ammo (mbt/artillery: ammo >= 0)
      const noAmmo = (typeof u.ammo === "number" && u.ammo === 0 && gun.mode !== "none");
      if (noAmmo) {
        goalPt = [mySpawn[0] * FP + FP / 2, mySpawn[1] * FP + FP / 2];
      }

      // decide whether to stop and shoot
      const fireReady = !!target && inRange && u.reload === 0 && !noAmmo;
      const nearReady = !!target && inRange && u.reload <= 30 && !noAmmo;
      const isGuard = o.objectives && o.objectives.some(ob => ob.owner === side &&
        dist(u.x, u.y, ob.x, ob.y) / FP <= (ob.radius / FP) * 0.85);
      const stopToShoot = (u.kind !== "scout")
        ? (nearReady && (isGuard || (gun.mode === "direct" && distT <= gun.maxRange * 0.9)))
        : (nearReady && distT <= gun.maxRange * 0.75);

      // --- movement ---
      const atGoal = goalPt && dist(u.x, u.y, goalPt[0], goalPt[1]) < 0.9 * FP;
      if (o.canMove) {
        if (u.blocked) {
          order.throttle = -Math.round(FP * 0.7);
          order.steer = Math.round(FP * 0.8);
          m.path = null; m.pathTick = -999;
        } else if (stopToShoot || (atGoal && noAmmo === false)) {
          order.throttle = 0;
        } else if (goalPt) {
          const gx = ti(goalPt[0]), gy = ti(goalPt[1]);
          const key = gx + "," + gy;
          if (m.goalKey !== key || !m.path || (o.tick - m.pathTick) > 30) {
            const sx = ti(u.x), sy = ti(u.y);
            m.path = bfs(sx, sy, gx, gy);
            m.goalKey = key; m.pathTick = o.tick;
          }
          let wp = goalPt;
          if (m.path && m.path.length > 1) {
            // follow the path: aim at the centre of the next tile, skipping ones we already pass
            let idx = 0;
            while (idx < m.path.length - 1 && dist(u.x, u.y, m.path[idx][0] * FP + FP / 2, m.path[idx][1] * FP + FP / 2) < 0.75 * FP) idx++;
            wp = [m.path[idx][0] * FP + FP / 2, m.path[idx][1] * FP + FP / 2];
          }
          let want = angleTo(u.x, u.y, wp[0], wp[1]);
          // final approach: no need to zig-zag when close
          const dAng = angDiff(u.heading, want);
          order.steer = Math.max(-FP, Math.min(FP, Math.round((dAng / (spec.turnRate || 1)) * FP)));
          order.throttle = Math.abs(dAng) > 700 ? Math.round(FP * 0.25) : FP;
        }
      }

      // --- aiming and firing ---
      if (target && gun.mode === "direct") {
        // lead a moving target: flight ticks = distance / shellSpeed (both Q16.16)
        const flight = Math.min(100, Math.round(distT / Math.max(1, gun.shellSpeed || 196608)));
        const hd = (target.heading / FULL) * 2 * Math.PI;
        const spd = target.speed || 0;
        const ax = Math.round(target.x + Math.cos(hd) * spd * flight);
        const ay = Math.round(target.y + Math.sin(hd) * spd * flight);
        order.aimAt = [ax, ay];
        const aimed = Math.abs(angDiff(u.turret, angleTo(u.x, u.y, ax, ay))) <= gun.aimTolerance;
        if (fireReady && aimed && !friendlyInLine(o, u, target.x, target.y)) {
          // stop for accuracy on the firing tick
          order.throttle = 0;
          order.fire = true;
        }
      } else if (target && gun.mode === "indirect") {
        if (fireReady && !noAmmo) {
          // lead the target: shell flight = 2 s + 0.05 s/tile = (40 + distTiles) ticks ; speed in FP/tick
          const tiles = distT / FP;
          const flightTicks = 40 + tiles;
          const spd = (target.speed || 0); // FP tiles per tick (approx; sign unclear) — small lead
          let px = target.x, py = target.y;
          if (spd) {
            const hd = (target.heading / FULL) * 2 * Math.PI;
            px += Math.cos(hd) * spd * flightTicks * 0.5;
            py += Math.sin(hd) * spd * flightTicks * 0.5;
          }
          order.fire = [Math.round(px), Math.round(py)];
        }
      }

      orders.push(order);
    }
    return { units: orders };
  },
};
