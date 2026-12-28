// Compiled copy of SwitchSim (emulate.py), for runs of millions of clock edges.
// Rules, constants and results are the same; tests/test_fastsim.py compares both. Reads a job from stdin:
//
//   nets power ground transistors
//   gate source drain is_nmos width length      one line per transistor
//   watched net net ...
//   set net value                               any number of commands
//   clock net edges
//   pair a b                                    from now on count the edges after which a is 1 and b is 0
//   hold 0 0                                    write "hold net alone any": how many edges at most every net kept a level
//                                               without a driver, as the largest of the nets joined to it, and at all
//   pairs 0 0                                   write "pair a b edges"
//
// Writes "edge net value" for every watched net at the start and whenever it has changed after a command or an edge.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <queue>
#include <tuple>
#include <vector>

namespace {

const double kClock = 0.02;      // delay of a net that switches pass gates, against any other
const double kPSlower = 2.5;     // resistance of a PMOS against an NMOS of equal shape
const double kStrong = 0.65;     // share of the pull that wins a fight
const size_t kLatch = 12;        // nets in which a fight may be meant
const int kMaxFlips = 24;        // a net that changes more often within one step is frozen

struct Channel { int to, gate, on; double r; };
struct Device { int source, drain; };
struct Target { int net, value; double wait; };
using Nets = std::vector<int>;
using Ohms = std::vector<double>;    // resistance to a source of a level; negative: none

class Sim {
 public:
  Sim(int nets, int vdd, int gnd)
      : vdd_(vdd), gnd_(gnd), channels_(nets), gates_(nets), cap_(nets, 0.2), slow_(nets, 1.0), value_(nets, 0), forced_(nets, -1),
        seen_(nets, 0), done_(nets, 0), flips_(nets, 0), queued_(nets, 0), due_at_(nets, 0.0), due_value_(nets, -1),
        up_(nets, -1), down_(nets, -1), good0_(nets, -1), good1_(nets, -1), since_(nets, -1), longest_(nets, 0),
        adrift_(nets, -1), drift_(nets, 0) {
    value_[vdd] = 1;
  }

  void add(int gate, int source, int drain, bool nmos, double w, double l) {
    const double r = std::max(l, 1.0) / std::max(w, 1.0) * (nmos ? 1.0 : kPSlower);
    channels_[source].push_back({drain, gate, nmos, r});
    channels_[drain].push_back({source, gate, nmos, r});
    gates_[gate].push_back({source, drain});
    cap_[gate] += w * l / 1000.0;
    cap_[source] += w / 200.0;
    cap_[drain] += w / 200.0;
    if (!rail(source) && !rail(drain)) slow_[gate] = kClock;
  }

  void start() {
    Nets all;
    for (int n = 0; n < (int)channels_.size(); n++)
      if (!channels_[n].empty() || !gates_[n].empty()) all.push_back(n);
    settle(all);
  }

  void drive(int net, int value) {
    forced_[net] = value;
    Nets dirty{net};
    if (value_[net] != value) change(net, value, dirty);
    settle(dirty);
  }

  int value(int net) const { return value_[net]; }

  void tick() { edge_++; }

  void holds() const {
    for (int n = 0; n < (int)value_.size(); n++) {
      const long k = std::max(longest_[n], since_[n] < 0 ? 0 : edge_ - since_[n]);
      const long m = std::max(drift_[n], adrift_[n] < 0 ? 0 : edge_ - adrift_[n]);
      if (m > 0) printf("hold %d %ld %ld\n", n, k, m);
    }
  }

 private:
  bool rail(int n) const { return n == vdd_ || n == gnd_; }

  void change(int net, int value, Nets& dirty) {
    value_[net] = value;
    for (const Device& t : gates_[net]) dirty.push_back(t.source), dirty.push_back(t.drain);
  }

  // Nets joined to one by conducting channels.
  void group(int start, Nets& out) {
    ++seen_stamp_;
    out.assign(1, start);
    seen_[start] = seen_stamp_;
    for (size_t i = 0; i < out.size(); i++)
      for (const Channel& c : channels_[out[i]])
        if (value_[c.gate] == c.on && !rail(c.to) && seen_[c.to] != seen_stamp_) seen_[c.to] = seen_stamp_, out.push_back(c.to);
  }

  // Resistance from every net of a group to the nearest source of a level. With `well` only over channels that
  // pass this level completely: 1 over PMOS, 0 over NMOS.
  void pull(const Nets& grp, int level, bool well, Ohms& best) {
    const int source = level ? vdd_ : gnd_;
    work_.clear();
    for (int q : grp) best[q] = -1;
    for (int q : grp) {
      double r = forced_[q] == level ? 0.01 : -1;
      for (const Channel& c : channels_[q])
        if (c.to == source && value_[c.gate] == c.on && !(well && c.on == level) && (r < 0 || c.r < r)) r = c.r;
      if (r >= 0) best[q] = r, work_.push_back(q), queued_[q] = 1;
    }
    for (size_t i = 0; i < work_.size(); i++) {
      const int q = work_[i];
      queued_[q] = 0;
      for (const Channel& c : channels_[q]) {
        if (value_[c.gate] != c.on || rail(c.to) || forced_[c.to] >= 0 || (well && c.on == level)) continue;
        const double r = best[q] + c.r;
        if (best[c.to] >= 0 && r >= best[c.to]) continue;
        best[c.to] = r;
        if (!queued_[c.to]) queued_[c.to] = 1, work_.push_back(c.to);
      }
    }
  }

  // What every net of a group goes to, and after which delay.
  void targets(const Nets& grp, std::vector<Target>& out) {
    out.clear();
    pull(grp, 1, false, up_);
    pull(grp, 0, false, down_);
    bool any = false, fight = false;
    for (int q : grp) any |= up_[q] >= 0 || down_[q] >= 0, fight |= up_[q] >= 0 && down_[q] >= 0;
    int keeper = -1;                               // of a group without a driver the largest net keeps the level
    if (!any)
      for (int q : grp)
        if (keeper < 0 || cap_[q] > cap_[keeper] || (cap_[q] == cap_[keeper] && q < keeper)) keeper = q;
    for (int q : grp) {
      if (q == keeper && since_[q] < 0) since_[q] = edge_;
      if (q != keeper && since_[q] >= 0) longest_[q] = std::max(longest_[q], edge_ - since_[q]), since_[q] = -1;
      if (!any && adrift_[q] < 0) adrift_[q] = edge_;
      if (any && adrift_[q] >= 0) drift_[q] = std::max(drift_[q], edge_ - adrift_[q]), adrift_[q] = -1;
    }
    if (!any) {                                    // nobody drives: the charges mix
      double all = 0, high = 0;
      for (int q : grp) all += cap_[q], high += cap_[q] * value_[q];
      for (int q : grp) out.push_back({q, 2 * high > all, 0.5 * cap_[q]});
      return;
    }
    const bool ask = fight && grp.size() <= kLatch;
    if (ask) pull(grp, 0, true, good0_), pull(grp, 1, true, good1_);
    for (int q : grp) {
      const double a = up_[q], b = down_[q];
      if (forced_[q] >= 0) {
        out.push_back({q, forced_[q], 0.0});
      } else if (a < 0 || b < 0) {
        out.push_back({q, b < 0, (b < 0 ? a : b) * cap_[q] * slow_[q]});
      } else {
        const double share = b / (a + b);          // conductance to power over the sum of both
        int to = share >= kStrong ? 1 : share <= 1 - kStrong ? 0 : value_[q];
        double delay = slow_[q];
        const bool one = ask && good1_[q] >= 0, zero = ask && good0_[q] >= 0;
        if (one != zero && to != (int)one) to = one, delay = 1.0;
        out.push_back({q, to, a * b / (a + b) * cap_[q] * delay});
      }
    }
  }

  void settle(Nets dirty) {
    dirty.insert(dirty.end(), undefined_.begin(), undefined_.end());      // try again
    undefined_.clear();
    double now = 0;
    Nets grp, flipped, planned;
    std::vector<Target> want;
    while (!dirty.empty()) {
      ++done_stamp_;
      for (int s : dirty) {
        if (rail(s) || done_[s] == done_stamp_) continue;
        group(s, grp);
        for (int q : grp) done_[q] = done_stamp_;
        targets(grp, want);
        for (const Target& t : want) {
          if (t.value == value_[t.net]) {
            due_value_[t.net] = -1;                // the cause of a change on its way is gone
          } else if (due_value_[t.net] != t.value || due_at_[t.net] > now + t.wait) {
            due_value_[t.net] = t.value, due_at_[t.net] = now + t.wait;
            planned.push_back(t.net);
            queue_.push({now + t.wait, t.net, t.value});
          }
        }
      }
      dirty.clear();
      while (!queue_.empty() && dirty.empty()) {
        now = std::get<0>(queue_.top());
        while (!queue_.empty() && std::get<0>(queue_.top()) == now) {     // equal times change together
          const auto [at, q, to] = queue_.top();
          queue_.pop();
          if (due_value_[q] != to || due_at_[q] != at) continue;
          due_value_[q] = -1;
          if (!flips_[q]) flipped.push_back(q);
          if (++flips_[q] > kMaxFlips) undefined_.push_back(q);
          else change(q, to, dirty);
        }
      }
    }
    for (int q : flipped) flips_[q] = 0;
    for (int q : planned) due_value_[q] = -1;
    std::sort(undefined_.begin(), undefined_.end());
    undefined_.erase(std::unique(undefined_.begin(), undefined_.end()), undefined_.end());
  }

  using Event = std::tuple<double, int, int>;      // when, net, value
  int vdd_, gnd_;
  std::vector<std::vector<Channel>> channels_;
  std::vector<std::vector<Device>> gates_;
  std::vector<double> cap_, slow_;
  std::vector<uint8_t> value_;
  Nets forced_;
  std::vector<int64_t> seen_, done_;               // stamps, so nothing has to be cleared
  Nets flips_, queued_;
  std::vector<double> due_at_;
  Nets due_value_, undefined_, work_;
  Ohms up_, down_, good0_, good1_;
  std::vector<long> since_, longest_;              // edge since which a net keeps a level alone, and the longest such time
  std::vector<long> adrift_, drift_;               // the same for every net without a driver
  long edge_ = 0;
  int64_t seen_stamp_ = 0, done_stamp_ = 0;
  std::priority_queue<Event, std::vector<Event>, std::greater<Event>> queue_;
};

}  // namespace

int main() {
  int nets, vdd, gnd, devices, k;
  if (scanf("%d %d %d %d", &nets, &vdd, &gnd, &devices) != 4) return 1;
  Sim sim(nets, vdd, gnd);
  for (int i = 0; i < devices; i++) {
    int g, s, d, nmos;
    double w, l;
    if (scanf("%d %d %d %d %lf %lf", &g, &s, &d, &nmos, &w, &l) != 6) return 1;
    sim.add(g, s, d, nmos, w, l);
  }
  if (scanf("%d", &k) != 1) return 1;
  Nets watch(k), last(k, -1);
  for (int& q : watch)
    if (scanf("%d", &q) != 1) return 1;
  long edge = 0;
  struct Pair { int a, b; long n; };
  std::vector<Pair> pairs;
  auto report = [&] {
    for (int j = 0; j < k; j++)
      if (sim.value(watch[j]) != last[j]) printf("%ld %d %d\n", edge, watch[j], last[j] = sim.value(watch[j]));
  };
  sim.start();
  report();
  char what[8];
  int net;
  long n;
  while (scanf("%7s %d %ld", what, &net, &n) == 3) {
    if (!strcmp(what, "set")) {
      sim.drive(net, (int)n);
      report();
    } else if (!strcmp(what, "clock")) {
      for (long i = 0; i < n; i++) {
        sim.tick();
        sim.drive(net, !sim.value(net));
        edge++;
        for (Pair& p : pairs) p.n += sim.value(p.a) && !sim.value(p.b);
        report();
      }
    } else if (!strcmp(what, "pair")) {
      pairs.push_back({net, (int)n, 0});
    } else if (!strcmp(what, "pairs")) {
      for (const Pair& p : pairs) printf("pair %d %d %ld\n", p.a, p.b, p.n);
    } else if (!strcmp(what, "hold")) {
      sim.holds();
    } else {
      return 1;
    }
  }
}
