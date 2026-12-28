// Places the parts of a board on a grid of equal slots, and routes its nets on two layers.
//
//   layout place < job     columns rows, pitch x y, pull, moves, seed, parts, nets, points; per slot: its area, parts
//                          only move inside theirs (-1: closed); per part: pins, slot, turn,
//                          bound (0 free, 1 keeps its slot, 2 may only turn by half), wanted x y, then net dx dy per pin;
//                          per point (a pin that is not on the grid): net x y
//   layout route < job     cells x y, rounds, nets, pads, closed areas; per pad: net, on a plane, layer (0 top, 1 bottom,
//                          2 both), cells inside it, cells closed for foreign tracks, for foreign vias, for any via
//
// Placing: simulated annealing. Parts swap slots or turn; what counts is the length of the wires, and a little the distance
// from the place their transistor has on the die, so the board keeps the look of the chip.
//
// Routing: negotiated congestion (PathFinder, McMurchie and Ebeling 1995). Every net takes its cheapest way over a grid,
// first regardless of the others. A cell that two nets want gets more expensive from round to round, until no two share one.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <random>
#include <unordered_map>
#include <vector>

namespace {

int number() {
  int v;
  if (scanf("%d", &v) != 1) exit(2);
  return v;
}
double real() {
  double v;
  if (scanf("%lf", &v) != 1) exit(2);
  return v;
}

// ---------------------------------------------------------------------------------------------------------- placing

struct Pin { int net; double x, y; };
struct Part { std::vector<Pin> pins; int slot, turn, bound; double wx, wy; };

int place() {
  const int nx = number(), ny = number();
  const double px = real(), py = real(), pull = real();
  const long moves = number();
  const int seed = number(), n = number(), nets = number(), points = number();
  std::vector<int> area(nx * ny);
  for (int& a : area) a = number();
  std::vector<Part> parts(n);
  std::vector<std::vector<std::pair<int, int>>> of(nets);
  std::vector<int> at(nx * ny, -1);
  for (int i = 0; i < n; i++) {
    Part& p = parts[i];
    p.pins.resize(number()), p.slot = number(), p.turn = number(), p.bound = number(), p.wx = real(), p.wy = real();
    for (int k = 0; k < (int)p.pins.size(); k++) {
      p.pins[k].net = number(), p.pins[k].x = real(), p.pins[k].y = real();
      if (p.pins[k].net >= 0) of[p.pins[k].net].push_back({i, k});
    }
    at[p.slot] = i;
  }
  std::vector<std::vector<std::pair<double, double>>> still(nets);
  for (int i = 0; i < points; i++) {
    const int k = number();
    const double x = real(), y = real();
    if (k >= 0) still[k].push_back({x, y});
  }
  auto pin = [&](const Part& p, const Pin& q, double& x, double& y) {
    static const int c[4] = {1, 0, -1, 0}, s[4] = {0, 1, 0, -1};
    x = (p.slot % nx + 0.5) * px + c[p.turn] * q.x - s[p.turn] * q.y;
    y = (p.slot / nx + 0.5) * py + s[p.turn] * q.x + c[p.turn] * q.y;
  };
  auto length = [&](int net) {
    double x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9, x, y;
    for (auto [i, k] : of[net]) pin(parts[i], parts[i].pins[k], x, y), x0 = std::min(x0, x), x1 = std::max(x1, x), y0 = std::min(y0, y), y1 = std::max(y1, y);
    for (auto [a, b] : still[net]) x0 = std::min(x0, a), x1 = std::max(x1, a), y0 = std::min(y0, b), y1 = std::max(y1, b);
    return of[net].size() + still[net].size() < 2 ? 0.0 : (x1 - x0) + (y1 - y0);
  };
  auto away = [&](const Part& p) {
    const double x = (p.slot % nx + 0.5) * px - p.wx, y = (p.slot / nx + 0.5) * py - p.wy;
    return pull * std::sqrt(x * x + y * y);
  };
  std::vector<double> len(nets);
  double total = 0;
  for (int k = 0; k < nets; k++) total += len[k] = length(k);
  const double before = total;
  std::mt19937 rnd(seed);
  std::uniform_real_distribution<double> unit(0, 1);
  std::vector<int> stamp(nets, 0), touched;
  std::vector<double> fresh;
  int now = 0;
  const double hot = 3.0, cold = 0.02;
  for (long m = 0; m < moves; m++) {
    const double done = (double)m / moves, temp = hot * std::pow(cold / hot, done);
    const int reach = std::max(1, (int)std::lround(8 * (1 - done)));
    const int a = rnd() % n;
    Part& p = parts[a];
    const bool turning = unit(rnd) < 0.3;
    if (p.bound & 1 && !turning) continue;
    int other = -1, slot = p.slot;
    const int old_slot = p.slot, old_turn = p.turn;
    if (turning) {
      p.turn = (p.turn + (p.bound & 2 ? 2 : 1 + rnd() % 3)) % 4;
    } else {
      const int x = old_slot % nx + (int)(rnd() % (2 * reach + 1)) - reach, y = old_slot / nx + (int)(rnd() % (2 * reach + 1)) - reach;
      if (x < 0 || y < 0 || x >= nx || y >= ny) continue;
      slot = y * nx + x, other = at[slot];
      if (slot == old_slot || area[slot] != area[old_slot] || (other >= 0 && parts[other].bound & 1)) continue;
    }
    double change = -away(p) - (other >= 0 ? away(parts[other]) : 0);
    p.slot = slot;
    if (other >= 0) parts[other].slot = old_slot;
    change += away(p) + (other >= 0 ? away(parts[other]) : 0);
    ++now, touched.clear(), fresh.clear();
    for (int i : {a, other}) {
      if (i < 0) continue;
      for (const Pin& q : parts[i].pins)
        if (q.net >= 0 && stamp[q.net] != now) stamp[q.net] = now, touched.push_back(q.net), fresh.push_back(length(q.net)), change += fresh.back() - len[q.net];
    }
    if (change <= 0 || unit(rnd) < std::exp(-change / temp)) {
      for (size_t i = 0; i < touched.size(); i++) total += fresh[i] - len[touched[i]], len[touched[i]] = fresh[i];
      if (!turning) at[old_slot] = other, at[slot] = a;
    } else {
      p.slot = old_slot, p.turn = old_turn;
      if (other >= 0) parts[other].slot = slot;
    }
  }
  fprintf(stderr, "wires %.0f -> %.0f mm\n", before, total);
  for (const Part& p : parts) printf("%d %d\n", p.slot, p.turn);
  return 0;
}

// ---------------------------------------------------------------------------------------------------------- routing

struct Pad { int net, plane, layer, x0, y0, x1, y1; };

class Router {
 public:
  int nx, ny, size;
  std::vector<Pad> pads;
  std::vector<std::vector<int>> pads_of;           // of every net
  std::vector<int> owner[2], via_owner;            // -1 free, -2 closed, otherwise only for this net
  std::vector<uint16_t> tracks[2], halo;           // nets with a track in a cell; vias of nets that reach a cell
  std::vector<float> past[2], past_via;
  struct Tree { std::vector<int> nodes, from, vias, cells; };      // nodes: layer * size + cell, with where each came from
  std::vector<Tree> trees;
  double press = 1.0;

  void start() {
    size = nx * ny;
    for (int l = 0; l < 2; l++) owner[l].assign(size, -1), tracks[l].assign(size, 0), past[l].assign(size, 0);
    via_owner.assign(size, -1), halo.assign(size, 0), past_via.assign(size, 0);
    best_.assign(2 * size, 0), from_.assign(2 * size, -1), seen_.assign(2 * size, 0), done_.assign(2 * size, 0);
    mine_.assign(2 * size, 0), goal_.assign(2 * size, 0), stop_.assign(size, 0);
  }

  void claim(std::vector<int>& own, int net, int x0, int y0, int x1, int y1) {
    for (int y = std::max(y0, 0); y <= std::min(y1, ny - 1); y++)
      for (int x = std::max(x0, 0); x <= std::min(x1, nx - 1); x++) {
        int& o = own[y * nx + x];
        o = o == -1 || o == net ? net : -2;
      }
  }
  void close(std::vector<int>& own, int x0, int y0, int x1, int y1) {
    for (int y = std::max(y0, 0); y <= std::min(y1, ny - 1); y++)
      for (int x = std::max(x0, 0); x <= std::min(x1, nx - 1); x++) own[y * nx + x] = -2;
  }

  void book(const Tree& t, int by) {
    for (int c : t.cells) tracks[c / size][c % size] += by;
    for (int v : t.vias)
      for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) halo[v + dy * nx + dx] += by;
  }

  // How many other nets a track in this cell, or a via, would touch.
  int clash(int layer, int c) const { return tracks[layer][c] + halo[c]; }
  int clash_via(int c) const {
    int k = halo[c];
    for (int dy = -1; dy <= 1; dy++)
      for (int dx = -1; dx <= 1; dx++) k += tracks[0][c + dy * nx + dx] + tracks[1][c + dy * nx + dx];
    return k;
  }
  bool conflict(const Tree& t) {                   // the tree itself is booked
    ++mine_now_;
    for (int c : t.cells) mine_[c] = mine_now_;
    for (int c : t.cells) {
      if (tracks[c / size][c % size] > 1) return true;
      int own = 0;
      const int x = c % size % nx, y = c % size / nx;
      for (int v : t.vias) own += std::abs(v % nx - x) <= 1 && std::abs(v / nx - y) <= 1;
      if (halo[c % size] > own) return true;
    }
    for (int v : t.vias)
      for (int l = 0; l < 2; l++)
        for (int dy = -1; dy <= 1; dy++)
          for (int dx = -1; dx <= 1; dx++) {
            const int c = v + dy * nx + dx;
            if (tracks[l][c] > (mine_[l * size + c] == mine_now_)) return true;
          }
    return false;
  }

  bool route(int net) {
    Tree& t = trees[net];
    t = Tree();
    const std::vector<int>& ps = pads_of[net];
    auto add_pad = [&](int p, std::vector<int>& mark, int value) {
      const Pad& q = pads[p];
      for (int l = 0; l < 2; l++)
        if (q.layer == l || q.layer == 2)
          for (int y = q.y0; y <= q.y1; y++)
            for (int x = q.x0; x <= q.x1; x++) mark[l * size + y * nx + x] = value;
    };
    std::vector<char> joined(ps.size(), 0);
    bool whole = true;
    std::vector<int> sources;
    const bool plane = pads[ps[0]].plane;
    for (size_t first = 0; first < ps.size(); first++) {
      if (joined[first]) continue;
      if (first && !plane) break;
      // for a plane every pad looks for its own via; for a signal the tree grows from the first pad
      if (!plane)
        for (size_t i = 1; i < ps.size(); i++) add_pad(ps[i], goal_, stamp_goal_ + (int)i);
      sources.clear();
      auto seed = [&](int p) {
        const Pad& q = pads[p];
        for (int l = 0; l < 2; l++)
          if (q.layer == l || q.layer == 2)
            for (int y = q.y0; y <= q.y1; y++)
              for (int x = q.x0; x <= q.x1; x++) sources.push_back(l * size + y * nx + x);
      };
      seed(ps[first]);
      joined[first] = 1;
      size_t left = plane ? 1 : ps.size() - 1;
      while (left--) {
        const int end = search(net, sources, plane, ps, joined);
        if (end < 0) {
          whole = false;
          break;
        }
        // walk back
        std::vector<int> way;
        for (int c = end; c >= 0; c = from_[c]) way.push_back(c);
        for (size_t i = 0; i < way.size(); i++) {
          const int c = way[i], p = i + 1 < way.size() ? way[i + 1] : -1;
          t.nodes.push_back(c), t.from.push_back(p);
          if (p >= 0 && c / size != p / size) t.vias.push_back(c % size);
          sources.push_back(c);
        }
        if (plane) {
          t.vias.push_back(end % size);
        } else {
          const int k = goal_[end] - stamp_goal_;
          joined[k] = 1;
          seed(ps[k]);
        }
      }
      if (!plane) break;
    }
    stamp_goal_ += (int)ps.size() + 1;
    std::sort(t.vias.begin(), t.vias.end());
    t.vias.erase(std::unique(t.vias.begin(), t.vias.end()), t.vias.end());
    t.cells = t.nodes;
    std::sort(t.cells.begin(), t.cells.end());
    t.cells.erase(std::unique(t.cells.begin(), t.cells.end()), t.cells.end());
    return whole;
  }

  struct Line { int layer, a, b; };                // cells of its ends

  // The tree as lines: corners are cut at 45 degrees where nothing is in the way.
  std::vector<Line> lines(int net) {
    Tree& t = trees[net];
    std::unordered_map<int, std::array<bool, 4>> way;                   // to the left, right, up, down
    std::unordered_map<int, int> also;                                  // nodes at which something else ends
    const int d[4] = {-1, 1, -nx, nx};
    for (size_t i = 0; i < t.nodes.size(); i++) {
      const int a = t.nodes[i], b = t.from[i];
      if (b < 0 || a / size != b / size) continue;
      for (int k = 0; k < 4; k++)
        if (b - a == d[k]) way[a][k] = way[b][k ^ 1] = true;
    }
    for (int v : t.vias) also[v] = also[size + v] = 1;
    for (int p : pads_of[net])
      for (int l = 0; l < 2; l++)
        if (pads[p].layer == l || pads[p].layer == 2)
          for (int y = pads[p].y0; y <= pads[p].y1; y++)
            for (int x = pads[p].x0; x <= pads[p].x1; x++) also[l * size + y * nx + x] = 1;
    auto ways = [&](int c) { const auto& w = way[c]; return w[0] + w[1] + w[2] + w[3]; };
    auto plain = [&](int c, int k) { return !also.count(c) && ways(c) == 2 && way[c][k] && way[c][k ^ 1]; };
    auto corner = [&](int c) { return !also.count(c) && ways(c) == 2 && way[c][0] != way[c][1]; };
    auto open = [&](int c) {
      const int o = owner[c / size][c % size];
      return (o == -1 || o == net) && !tracks[c / size][c % size] && !halo[c % size];
    };
    std::vector<int> nodes;
    for (auto& [c, w] : way) nodes.push_back(c);
    std::sort(nodes.begin(), nodes.end());
    std::vector<Line> out;
    book(t, -1);
    for (int c : nodes) {
      if (!corner(c)) continue;
      const int h = way[c][0] ? 0 : 1, v = way[c][2] ? 2 : 3;
      auto arm = [&](int k) {
        int n = 1;
        while (plain(c + n * d[k], k)) n++;
        return corner(c + n * d[k]) ? n / 2 : n;                         // leave the other corner its half
      };
      for (int n = std::min({arm(h), arm(v), 8}); n > 0; n--) {
        std::vector<int> cells;
        for (int i = 0; i <= n; i++) cells.push_back(c + i * d[h] + (n - i) * d[v]);
        for (int i = 0; i < n; i++) cells.push_back(c + i * d[h] + (n - 1 - i) * d[v]), cells.push_back(c + (i + 1) * d[h] + (n - i) * d[v]);
        if (!std::all_of(cells.begin(), cells.end(), open)) continue;
        for (int k : {h, v})
          for (int i = 0; i < n; i++) way[c + i * d[k]][k] = way[c + (i + 1) * d[k]][k ^ 1] = false;
        also[c + n * d[h]] = also[c + n * d[v]] = 1;
        out.push_back({c / size, (c + n * d[h]) % size, (c + n * d[v]) % size});
        t.cells.insert(t.cells.end(), cells.begin(), cells.end());
        break;
      }
    }
    std::sort(t.cells.begin(), t.cells.end());
    t.cells.erase(std::unique(t.cells.begin(), t.cells.end()), t.cells.end());
    book(t, 1);
    for (int c : nodes)
      for (int k : {1, 3}) {
        if (!way[c][k] || (plain(c, k) && way[c - d[k]][k])) continue;   // starts further back
        int e = c + d[k];
        while (plain(e, k)) e += d[k];
        out.push_back({c / size, c % size, e % size});
      }
    return out;
  }

 private:
  float step(int net, int layer, int c) const {
    const int o = owner[layer][c];
    if (o != -1 && o != net) return -1;
    return (1.0f + past[layer][c]) * (1.0f + (float)press * clash(layer, c));
  }

  int search(int net, const std::vector<int>& sources, bool plane, const std::vector<int>& ps, const std::vector<char>& joined) {
    using Item = std::pair<float, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
    ++stamp_;
    // box of the pads still to be reached, for the estimate
    std::vector<std::pair<int, int>> want;
    if (!plane)
      for (size_t i = 0; i < ps.size(); i++)
        if (!joined[i]) want.push_back({(pads[ps[i]].x0 + pads[ps[i]].x1) / 2, (pads[ps[i]].y0 + pads[ps[i]].y1) / 2});
    if (want.size() > 6) want.clear();             // many: search evenly in all directions
    auto guess = [&](int c) {
      if (want.empty()) return 0.0f;
      const int x = c % size % nx, y = c % size / nx;
      int m = 1 << 30;
      for (auto [a, b] : want) m = std::min(m, std::max(0, std::abs(a - x) - 3) + std::max(0, std::abs(b - y) - 3));
      return (float)m;
    };
    auto put = [&](int c, float cost, int parent) {
      if (seen_[c] == stamp_ && best_[c] <= cost) return;
      seen_[c] = stamp_, best_[c] = cost, from_[c] = parent;
      heap.push({cost + guess(c), c});
    };
    for (int c : sources) put(c, 0, -1);
    while (!heap.empty()) {
      const int c = heap.top().second;
      heap.pop();
      if (done_[c] == stamp_) continue;
      done_[c] = stamp_;
      const int l = c / size, q = c % size, x = q % nx, y = q / nx;
      const bool inner = x > 0 && y > 0 && x < nx - 1 && y < ny - 1;
      if (!plane && goal_[c] > stamp_goal_ && !joined[goal_[c] - stamp_goal_]) return c;
      const bool via = inner && (via_owner[q] == -1 || via_owner[q] == net);
      const float drop = via ? (6.0f + past_via[q]) * (1.0f + (float)press * clash_via(q)) : -1;
      if (plane && via && stop_[q] == stamp_) return c;                  // the cheapest way to a via is settled
      if (plane && via && stop_[q] != stamp_) {                          // charge for the via, then settle it like a cell
        stop_[q] = stamp_, done_[c] = 0;
        const float cost = best_[c] + drop;
        seen_[c] = stamp_, best_[c] = cost - drop;
        heap.push({cost, c});
        // go on from here without a via as well
      }
      const int d[4] = {-1, 1, -nx, nx};
      const bool ok[4] = {x > 0, x < nx - 1, y > 0, y < ny - 1};
      for (int k = 0; k < 4; k++) {
        if (!ok[k]) continue;
        const float s = step(net, l, q + d[k]);
        if (s < 0) continue;
        const bool against = (k < 2) == (l == 1);                        // the lower layer prefers columns, the upper one rows
        const bool bend = from_[c] >= 0 && from_[c] / size == l && from_[c] % size != q - d[k];
        put(c + d[k], best_[c] + s * (against ? 1.35f : 1.0f) + (bend ? 0.3f : 0.0f), c);
      }
      if (!plane && via) {
        const float s = step(net, 1 - l, q);
        if (s >= 0) put((1 - l) * size + q, best_[c] + drop + s, c);
      }
    }
    return -1;
  }

  std::vector<float> best_;
  std::vector<int> from_, seen_, done_, mine_, goal_, stop_;
  int stamp_ = 0, mine_now_ = 0, stamp_goal_ = 1;
};

int route() {
  Router r;
  r.nx = number(), r.ny = number();
  const int rounds = number(), nets = number(), n = number(), closed = number();
  r.start();
  r.pads_of.resize(nets), r.trees.resize(nets);
  struct Reach { int t[4], v[4], o[4]; };
  std::vector<Reach> reach(n);
  for (int i = 0; i < n; i++) {
    Pad p;
    p.net = number(), p.plane = number(), p.layer = number(), p.x0 = number(), p.y0 = number(), p.x1 = number(), p.y1 = number();
    for (int& q : reach[i].t) q = number();
    for (int& q : reach[i].v) q = number();
    for (int& q : reach[i].o) q = number();
    r.pads.push_back(p);
    if (p.net >= 0) r.pads_of[p.net].push_back(i);
    for (int l = 0; l < 2; l++)
      if (p.layer == l || p.layer == 2) r.claim(r.owner[l], p.net < 0 ? -2 : p.net, reach[i].t[0], reach[i].t[1], reach[i].t[2], reach[i].t[3]);
    r.claim(r.via_owner, p.net < 0 ? -2 : p.net, reach[i].v[0], reach[i].v[1], reach[i].v[2], reach[i].v[3]);
  }
  for (const Reach& q : reach) r.close(r.via_owner, q.o[0], q.o[1], q.o[2], q.o[3]);      // no via in a pad, not even its own
  for (int i = 0; i < closed; i++) {                                                     // areas without any copper
    int x0 = number(), y0 = number(), x1 = number(), y1 = number();
    for (int l = 0; l < 2; l++) r.close(r.owner[l], x0, y0, x1, y1);
    r.close(r.via_owner, x0, y0, x1, y1);
  }
  std::vector<int> order;
  std::vector<long> span(nets, 0);
  for (int k = 0; k < nets; k++) {
    if (r.pads_of[k].empty() || (r.pads_of[k].size() < 2 && !r.pads[r.pads_of[k][0]].plane)) continue;
    int x0 = 1 << 30, x1 = 0, y0 = 1 << 30, y1 = 0;
    for (int p : r.pads_of[k]) x0 = std::min(x0, r.pads[p].x0), x1 = std::max(x1, r.pads[p].x1), y0 = std::min(y0, r.pads[p].y0), y1 = std::max(y1, r.pads[p].y1);
    span[k] = x1 - x0 + y1 - y0;
    order.push_back(k);
  }
  std::sort(order.begin(), order.end(), [&](int a, int b) { return span[a] != span[b] ? span[a] < span[b] : a < b; });
  std::vector<char> has(nets, 0), broken(nets, 0);
  int left = 0, stuck = 0;
  for (int round = 0; round < rounds; round++) {
    left = 0;
    for (int k : order) {
      if (has[k] && !r.conflict(r.trees[k])) continue;
      if (has[k]) r.book(r.trees[k], -1);
      broken[k] = !r.route(k);
      stuck += broken[k];
      has[k] = 1;
      r.book(r.trees[k], 1);
    }
    stuck = 0;
    for (int k : order) left += r.conflict(r.trees[k]), stuck += broken[k];
    fprintf(stderr, "round %d: %d nets in conflict, %d without a way\n", round + 1, left, stuck);
    if (!left) break;
    for (int l = 0; l < 2; l++)
      for (int c = 0; c < r.size; c++)
        if (r.tracks[l][c] > 1 || (r.tracks[l][c] && r.halo[c])) {
          const int over = r.tracks[l][c] + r.halo[c] - 1;
          r.past[l][c] += 0.4f * over, r.past_via[c] += 0.4f * over;
        }
    r.press = std::min(r.press * 2.0, 4000.0);
  }
  for (int k : order)
    if (broken[k] || r.conflict(r.trees[k])) printf("x %d\n", k);
  for (int k : order) {
    for (const Router::Line& q : r.lines(k)) printf("t %d %d %d %d\n", k, q.layer, q.a, q.b);
    for (int v : r.trees[k].vias) printf("v %d %d\n", k, v);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && !strcmp(argv[1], "place")) return place();
  if (argc == 2 && !strcmp(argv[1], "route")) return route();
  return 1;
}
