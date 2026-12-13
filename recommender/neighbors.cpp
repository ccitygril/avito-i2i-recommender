
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std;
using VI = vector<int>;
const int D = 86400;
const float H = 3600.f;
struct Meta {
  int id, mc, region, loc;
};
struct Event {
  int i, ts;
};
// Плотные индексы нужны только для адресации. Частоты и веса зависят от среза.
struct Dict {
  VI keys, values;
  int mask;
  void init(int bits) {
    mask = (1 << bits) - 1;
    keys.resize(mask + 1);
    values.assign(mask + 1, -1);
  }
  inline int slot(int k) const {
    unsigned v = unsigned(k) * 2654435761u;
    int j = (v ^ (v >> 16)) & mask;
    while (values[j] >= 0 && keys[j] != k) j = (j + 1) & mask;
    return j;
  }
  int get(int k) const { return values[slot(k)]; }
  int put(int k, int val) {
    int j = slot(k);
    if (values[j] < 0) {
      keys[j] = k;
      values[j] = val;
    }
    return values[j];
  }
};
static Dict item, user;
static vector<Event> E;
static vector<Meta> M;
static VI up;
static int nu, ni, nc;
using Pair = pair<int, int>;
struct Hash {
  size_t operator()(const Pair& p) const {
    return uint64_t(uint32_t(p.first)) * 11995408973635179863ULL + uint32_t(p.second);
  }
};
static unordered_map<Pair, VI, Hash> groups;
extern "C" int setup(int ncat, const Meta* cat, int n, const int* us, const int* it, const int* ts,
                     int bits, int ubits) {
  item.init(bits);
  user.init(ubits);
  nu = 0;
  nc = ncat;
  M.assign(cat, cat + nc);
  for (int i = 0; i < nc; i++) item.put(M[i].id, i);
  ni = nc;
  for (int k = 0; k < n; k++) {
    if (user.put(us[k], nu) == nu) nu++;
    if (item.put(it[k], ni) == ni) ni++;
  }
  up.assign(nu + 1, 0);
  E.resize(n);
  for (int k = 0; k < n; k++) up[user.get(us[k]) + 1]++;
  for (int k = 0; k < nu; k++) up[k + 1] += up[k];
  VI pos = up;
  for (int k = 0; k < n; k++) {
    int u = user.get(us[k]);
    E[pos[u]++] = {item.get(it[k]), ts[k]};
  }
  for (int u = 0; u < nu; u++)
    sort(E.begin() + up[u], E.begin() + up[u + 1],
         [](Event a, Event b) { return a.ts != b.ts ? a.ts > b.ts : a.i < b.i; });
  groups.clear();
  for (int i = 0; i < nc; i++) groups[{M[i].mc, M[i].region}].push_back(i);
  return ni;
}

struct Edge {
  int u, i, age, next;
  unsigned short views;
  unsigned char fav, chat;
  float w;
};
struct Stats {
  int head = -1, first = 0, last = 22 * D, lastmsg = 22 * D, lastfav = 22 * D;
  int v = 0, f = 0, m = 0, v7 = 0, f7 = 0, m7 = 0, v1 = 0, f1 = 0, m1 = 0, v6 = 0, m6 = 0, f6 = 0,
      vh = 0, vm = 0;
  int deg[3] = {}, buyers1 = 0, watch = 0, avgwatch = 0;
  float heat = 0;
};
static vector<Edge> edges;
static vector<Stats> market;
static VI beginU, ix;
static const int window[3] = {3 * D, 10 * D, 21 * D};
static int cutoff;
extern "C" int index_at(int t) {
  cutoff = t;
  ix.assign(ni, -1);
  beginU.resize(nu + 1);
  market.clear();
  edges.clear();
  market.reserve(min(ni, 10500000));
  edges.reserve(min(E.size(), size_t(50000000)));
  for (int u = 0; u < nu; u++) {
    beginU[u] = edges.size();
    int after = -1;
    for (int p = up[u]; p < up[u + 1]; p++) {
      Event e = E[p];
      int age = t - (e.ts >> 2);
      if (age <= 0) continue;
      if (age > window[2]) break;
      int k = e.ts & 3, i = e.i;
      int j = ix[i];
      if (j < 0) {
        ix[i] = j = market.size();
        market.emplace_back();
      }
      Stats& a = market[j];
      a.first = max(a.first, age);
      a.last = min(a.last, age);
      if (k == 0) {
        ++a.v;
        a.v7 += age <= 7 * D;
        a.v1 += age <= D;
        a.v6 += age <= D / 4;
        a.vh += age <= 3600;
        a.vm += age <= 900;
        int gap = age - after;
        if (after >= 0 && gap > 0 && gap <= 300) {
          a.watch++;
          a.avgwatch += gap;
        }
      } else if (k == 1) {
        a.f++;
        a.f7 += age <= 7 * D;
        a.f1 += age <= D;
        a.f6 += age <= D / 4;
        a.lastfav = min(a.lastfav, age);
      } else {
        a.m++;
        a.m7 += age <= 7 * D;
        a.m1 += age <= D;
        a.m6 += age <= D / 4;
        a.lastmsg = min(a.lastmsg, age);
      }
      after = age;
      if (a.head < beginU[u]) {
        if (int(edges.size()) - beginU[u] >= 300) continue;
        int prev = a.head;
        a.head = edges.size();
        edges.push_back({u, i, age, prev, 0, 0, 0, 0.f});
        for (int l = 0; l < 3; l++) a.deg[l] += age <= window[l];
        a.buyers1 += age <= D;
      }
      Edge& b = edges[a.head];
      if (k == 0)
        b.views++;
      else if (k == 1)
        b.fav = 1;
      else
        b.chat = 1;
    }
  }
  beginU[nu] = edges.size();
  for (Edge& e : edges)
    e.w = 1 + .32f * logf(max(1, (int)e.views)) + 1.35f * e.fav + 2.25f * e.chat;
  for (Stats& a : market) {
    a.heat = (2.f * a.vh + .55f * a.v6 + .1f * a.v1 + 3.f * a.m1 + 5.f * a.m6 + .5f * a.m7 + a.f1 +
              2.f * a.f6) /
             sqrtf(1.f + a.last / (12 * H));
  }
  return edges.size();
}
struct Request {
  int uid, aid, cat, reg, loc, at;
};
struct Vote {
  float mass = 0, best = 0, fav = 0, chat = 0, fresh = 0, score = 0, overlap = 0, source = 0,
        fromchat = 0;
  int count = 0, rank = 0;
};
struct Personal {
  int end = 0, first_touch = 0, ses = -1, gap_end = -1, adj = 0, focus = 0, last_focus = 0,
      interrupt = 0, resume = 0, prev_chat = 0;
  int v = 0, f = 0, m = 0, age = 100000000, first = 0, fage = 100000000, days = 0, session = 0,
      lastgap = -1;
  int pause = 0, watch = 0, watchmax = 0, watchn = 0, longv = 0, recent = 0, returns = 0, pos = 0;
  void add(int k, int a, int gap, int ses) {
    if (first > 0 && a - first > 1800) returns++;
    first = a;
    age = min(a, age);
    days |= (1 << (min(29, a / D)));
    session += (ses == 0);
    if (k == 0) {
      ++v;
      recent += a <= 21600;
      if (gap > 0 && gap <= 300) {
        watch += gap;
        watchn++;
        watchmax = max(gap, watchmax);
        longv += gap > 10;
        if (lastgap < 0) lastgap = gap;
      } else if (gap > 300)
        pause++;
    } else if (k == 1) {
      f++;
      fage = min(fage, a);
    } else
      m++;
  }
};
struct Town {
  int v = 0, f = 0, m = 0, v6 = 0, last = 100000000;
};
struct Flow {
  float next = 0, prev = 0, fast = 0, direct = 0, after_chat = 0, after_fav = 0, origin = 0,
        expect = 0;
  float support = 0, maximum = 0, today = 0, rankscore = 0, nearby = 0, cluster = 0;
  int hits = 0, rank = 0, shortest = 1000000, forward = 0, follows = 0;
};
struct Route {
  int pos, age;
  float scale;
  bool anchor, intent;
};
struct Candidate {
  int rr = 0, lr = 0;
  float rs = 0, ls = 0;
  Flow flow;
  int i, alsrank = 0, pop = 0, prank = 0;
  float als = 0, priority = 0;
  Vote graph[3];
  Candidate(int key = 0) : i(key) {}
};
struct Similar {
  float s = 0, intent = 0;
  int common = 0, seed = 0;
};
inline float dec(int age, float hours) { return expf(-age / (H * hours)); }
using Pool = unordered_map<int, Candidate>;
static inline Candidate& get(Pool& items, int i) { return items.try_emplace(i, i).first->second; }
static inline bool allowed(int i, const Request& q) {
  return i >= 0 && i < nc && M[i].mc == q.cat && M[i].region == q.reg && M[i].id != q.aid;
}
using Rank = pair<float, int>;
void best(vector<Rank>& order, int k) {
  auto cmp = [](const Rank& a, const Rank& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
  };
  if (int(order.size()) > k) {
    nth_element(order.begin(), order.begin() + k, order.end(), cmp);
    order.resize(k);
  }
  sort(order.begin(), order.end(), cmp);
}

// Каждое ребро соответствует последнему событию пары до T.
// Сопоставляем порядок недавних событий у покупателя и у соседей.
void sequence_votes(int u, const Request& q, int anchor, const vector<Rank>& peers, Pool& items,
                    const unordered_set<int>& block) {
  unordered_map<int, float> seed;
  for (int p = beginU[u]; p < beginU[u + 1] && seed.size() < 55; p++) {
    auto& e = edges[p];
    if (e.i != anchor && (e.i >= nc || M[e.i].mc != q.cat)) continue;
    float z = (.15f + .85f * dec(e.age, 72)) * (e.i == anchor ? 2.4f : 1.f) * e.w;
    seed[e.i] = z;
  }
  vector<Route> touch;
  touch.reserve(55);
  for (auto [sim, v] : peers) {
    touch.clear();
    int lo = beginU[v], hi = beginU[v + 1];
    for (int p = lo; p < hi; p++) {
      auto& e = edges[p];
      auto it = seed.find(e.i);
      if (it == seed.end()) continue;
      touch.push_back({p, e.age, it->second, e.i == anchor, (bool)(e.chat || e.fav)});
    }
    if (touch.empty()) continue;
    float base = powf(sim + .0000001f, .72f);
    for (int p = lo; p < hi; p++) {
      auto& e = edges[p];
      int i = e.i;
      if (!allowed(i, q) || block.count(i)) continue;
      float mass = 0, before = 0, peak = 0, source = 0, first = 0, intent = 0;
      int dt = 1000000, links = 0, near = 0;
      for (const auto& s : touch) {
        if (s.pos == p) continue;
        int gap = s.age - e.age, d = abs(gap), steps = abs(s.pos - p);
        if (d > 2 * D || steps > 50) continue;
        float z = s.scale / ((1.f + .26f * steps) * (1.f + d / 900.f));
        if (d < 1800) near++;
        if (gap > 0) {
          mass += z;
          dt = min(dt, d);
          links++;
          if (s.anchor) source += z;
          if (steps <= 2) first += z;
          if (s.intent) intent += z;
        } else if (gap < 0)
          before += z;
        peak = max(peak, z);
      }
      if (mass + before == 0) continue;
      auto& f = get(items, i).flow;
      f.hits++;
      f.forward += links;
      f.follows += links > 0;
      f.shortest = min(f.shortest, dt);
      float w = base * (.25f + .75f * dec(e.age, 108));
      f.next += w * mass;
      f.prev += w * before;
      f.fast += w * (dt <= 300);
      f.direct += w * first;
      f.origin += w * source;
      f.expect += w * intent;
      f.after_chat += w * mass * e.chat;
      f.after_fav += w * mass * e.fav;
      f.support += w;
      f.maximum = max(f.maximum, w * peak);
      if (e.age <= D) f.today += w * (mass + .3f * before);
      f.nearby += w * near;
      f.cluster = max(f.cluster, float(near));
    }
  }
  vector<Rank> order;
  for (auto& entry : items) {
    auto& f = entry.second.flow;
    if (f.hits == 0) continue;
    int i = entry.first;
    f.rankscore = (f.next + .42f * f.prev + f.origin + .9f * f.direct + f.today + 4 * f.after_chat +
                   f.after_fav) *
                  (M[i].loc == q.loc ? 1.4f : 1.f) / powf(2 + market[ix[i]].deg[2], .42f);
    order.emplace_back(f.rankscore, i);
  }
  best(order, 220);
  int j = 0;
  for (auto [z, i] : order) items[i].flow.rank = ++j;
}
void neighbors(const Request& q, int u, int anchor, int l, Pool& items,
               const unordered_set<int>& block) {
  vector<Rank> seeds;
  const int horizon = window[l];
  for (int p = beginU[u]; p < beginU[u + 1]; p++) {
    const Edge& e = edges[p];
    int i = e.i;
    if (e.age > horizon) break;
    int n = market[ix[i]].deg[l];
    if (n < 2 || n > 2500) continue;
    bool same = (i == anchor || (i < nc && M[i].mc == q.cat));
    if (!same && l < 2 && i < nc) continue;
    float w = e.w * dec(e.age, l == 0 ? 13 : (l == 1 ? 90 : 200)) * (i == anchor ? 1.85f : 1.f);
    if (l == 2) w *= (same ? 1.f : .25f) * (1.f + e.fav + 2 * e.chat);
    seeds.emplace_back(w, p);
  }
  best(seeds, l == 0 ? 28 : (l == 1 ? 48 : 80));
  unordered_map<int, Similar> sims;
  sims.reserve(512);
  for (auto [weight, p] : seeds) {
    const Edge& x = edges[p];
    const Stats& a = market[ix[x.i]];
    float base = weight * powf(2 + a.deg[l], l == 0 ? -.3f : (l == 1 ? -.5f : -.68f));
    for (int j = a.head; j >= 0; j = edges[j].next) {
      const auto& y = edges[j];
      if (y.u == u || y.age > horizon) continue;
      Similar& s = sims[y.u];
      float rel = base * y.w * (.5f + .5f * dec(y.age, l == 0 ? 24 : 100));
      s.s += rel;
      s.common++;
      s.intent += rel * (x.chat + .35f * x.fav);
      if (x.i == anchor) s.seed = 1;
    }
  }
  vector<Rank> selected;
  for (auto& entry : sims) {
    int peer = entry.first;
    Similar& s = entry.second;
    int degree = min(beginU[peer + 1] - beginU[peer], l == 0 ? 90 : 200);
    float affinity = s.s * powf(10 + degree, -.46f) * sqrtf(s.common / (s.common + 3.f));
    if (l == 0) affinity *= sqrtf(s.common);
    if (l == 2) affinity *= 1.f + .3f * min(8, s.common);
    selected.emplace_back(affinity, peer);
  }
  best(selected, l == 0 ? 260 : (l == 1 ? 240 : 380));
  if (l == 2) sequence_votes(u, q, anchor, selected, items, block);
  for (auto [vote, peer] : selected) {
    const Similar& s = sims[peer];
    for (int p = beginU[peer]; p < beginU[peer + 1]; p++) {
      const Edge& e = edges[p];
      if (e.age > horizon) break;
      int i = e.i;
      if (!allowed(i, q) || block.count(i)) continue;
      auto& v = get(items, i).graph[l];
      v.count++;
      v.best = max(v.best, vote);
      v.mass += vote;
      v.chat += vote * e.chat;
      v.fav += vote * e.fav;
      v.fresh += vote * dec(e.age, l == 0 ? 5 : 24);
      v.overlap = max(v.overlap, float(s.common));
      v.source += vote * s.seed;
      v.fromchat += vote * s.intent / (s.s + 1e-8f);
      v.score += vote * e.w * (.25f + .75f * dec(e.age, l == 0 ? 14 : (l == 1 ? 60 : 180)));
    }
  }
  vector<Rank> order;
  for (auto& entry : items) {
    Candidate& c = entry.second;
    Vote& v = c.graph[l];
    if (v.count == 0) continue;
    v.score = (v.score + v.chat * (l == 2 ? 4.f : 2.f) + v.fav + .9f * v.fresh) *
              (M[c.i].loc == q.loc ? 1.4f : 1.f) / powf(3.f + market[ix[c.i]].deg[l], .25f);
    order.emplace_back(v.score, c.i);
  }
  best(order, 350);
  int r = 0;
  for (auto [score, i] : order) items[i].graph[l].rank = ++r;
}
const int N = 420;
static const Stats empty_stats{};
static const Personal empty_p{};
int one(const Request& q, const int* alsid, const float* alsval, int nals, int* out, float* F,
        int nf) {
  int u = user.get(q.uid), anchor = item.get(q.aid);
  if (u < 0) return 0;
  unsigned vc = 0, fc = 0, mc = 0, gv = 0, gf = 0, gm = 0, gv6 = 0, gm6 = 0;
  int after = -1, session = 0, lastmsg = 100000000, sessionviews = 0;
  unordered_map<int, Personal> mine;
  unordered_map<int, Town> towns;
  unordered_set<int> blocked;
  int pending = 0, later = -1, later_type = -1;
  int seen_chat = 0, saved_chat = 0, slow_chat = 0;
  for (int j = up[u]; j < up[u + 1]; j++) {
    auto e = E[j];
    int i = e.i, a = cutoff - (e.ts >> 2), k = e.ts & 3;
    if (a <= 0) continue;
    if (after > 0 && a - after > 1800) session++;
    int gap = after < 0 ? -1 : a - after;
    after = a;
    if (k == 0) {
      vc++;
      sessionviews += session == 0;
    } else if (k == 1)
      fc++;
    else {
      mc++;
      blocked.insert(i);
    }
    if (later != i) {
      if (later >= 0 && later < nc && gap >= 0 && gap <= 1800) {
        auto& z = mine[later];
        z.adj += i == anchor;
        z.prev_chat += k == 2;
        z.resume += gap > 300;
      }
    }
    if (i >= nc) {
      later = i;
      later_type = k;
      continue;
    }
    auto& x = mine[i];
    if (x.ses < 0) {
      x.ses = session;
      x.gap_end = gap;
      x.end = (gap < 0 || gap > 1800);
      x.first_touch = k + 1;
      x.interrupt = later_type == 2;
    }
    if (later != i && k == 0 && gap >= 1 && gap <= 600) {
      x.focus += gap;
      if (x.last_focus == 0) x.last_focus = gap;
    }
    if (k == 0 && session == 0 && gap < 0) pending++;
    later = i;
    later_type = k;
    x.add(k, a, gap, session);
    if (M[i].mc != q.cat || M[i].region != q.reg) continue;
    auto& b = towns[M[i].loc];
    b.last = min(b.last, a);
    if (k == 0) {
      gv++;
      gv6 += a <= 21600;
      b.v++;
      b.v6 += a <= 21600;
    }
    if (k == 1) {
      gf++;
      b.f++;
    }
    if (k == 2) {
      gm++;
      gm6 += a <= 21600;
      b.m++;
      lastmsg = min(lastmsg, a);
    }
  }
  vector<Rank> recent;
  for (auto& entry : mine) {
    auto& a = entry.second;
    if (a.m) {
      seen_chat++;
      saved_chat += a.f > 0;
      slow_chat += a.first - a.age > 3600;
    }
    if (a.m || !allowed(entry.first, q)) continue;
    recent.emplace_back(-float(a.age), entry.first);
  }
  best(recent, int(recent.size()));
  Pool items;
  items.reserve(2048);
  int r = 0;
  for (auto [s, i] : recent) {
    Personal& a = mine[i];
    a.pos = ++r;
    if (r <= 145 || a.f) get(items, i).prank = r;
  }
  for (int j = 0; j < nals; j++) {
    int i = item.get(alsid[j]);
    if (!allowed(i, q) || blocked.count(i)) continue;
    Candidate& c = get(items, i);
    c.alsrank = j + 1;
    c.als = alsval[j];
  }
  for (int l = 0; l < 3; l++) neighbors(q, u, anchor, l, items, blocked);
  auto group = groups.find({q.cat, q.reg});
  int group_size = 0;
  if (group != groups.end()) {
    group_size = group->second.size();
    vector<Rank> hot;
    hot.reserve(group_size);
    for (int i : group->second) {
      if (i == anchor) continue;
      int j = ix[i];
      float val = j < 0 ? 0 : market[j].heat;
      if ((val > 0 || hot.size() < 130) && !blocked.count(i))
        hot.emplace_back(val * (M[i].loc == q.loc ? 2.f : 1.f), i);
    }
    best(hot, 70);
    int j = 0;
    for (auto [val, i] : hot) get(items, i).pop = ++j;
  }
  vector<Rank> order;
  auto rr = [](int r) { return r ? 1.f / (12 + r) : 0.f; };
  for (auto& entry : items) {
    Candidate& c = entry.second;
    auto& v = c.graph;
    float p = .88f * rr(v[0].rank) + 1.2f * rr(v[1].rank) + .87f * rr(v[2].rank) +
              .42f * rr(c.alsrank) + .26f * rr(c.pop);
    if (c.prank) {
      p += 1.95f * rr(c.prank);
      if (mine[c.i].f) p += .5f;
    }
    if (p > 0) order.emplace_back(p, c.i);
  }
  best(order, 320);
  // Отбираем отдельно редкие объявления и локальный спрос.
  vector<Rank> rare, local, geo;
  unordered_map<int, int> supply;
  unordered_map<int, float> pref;
  float allpref = 0;
  for (auto& entry : towns) {
    auto& b = entry.second;
    float v = (b.v6 + 2 * b.f + 4 * b.m + .35f * b.v) * (.35f + .65f * dec(b.last, 72));
    pref[entry.first] = v;
    allpref += v;
  }
  pref[q.loc] += 1;
  allpref += 1;
  auto affinity = [&](int loc) {
    auto it = pref.find(loc);
    return (it == pref.end() ? 0.f : it->second) / allpref;
  };
  float recent_heat = 0, personal_heat = 0;
  for (auto& entry : mine) {
    int i = entry.first;
    if (i >= nc || M[i].mc != q.cat || M[i].region != q.reg || ix[i] < 0) continue;
    auto& s = market[ix[i]];
    recent_heat += s.heat;
    personal_heat += logf(1 + s.v);
  }
  recent_heat /= 1.f + gv;
  personal_heat /= 1.f + recent.size();
  if (group != groups.end()) {
    for (int i : group->second) {
      if (i == anchor) continue;
      auto j = ix[i];
      if (j < 0) continue;
      auto& s = market[j];
      int loc = M[i].loc;
      supply[loc]++;
      if (blocked.count(i)) continue;
      float g = .07f + sqrtf(affinity(loc)) + .25f * (loc == q.loc);
      float z = g * (1 + s.m1 * 4 + s.f1 * 1.5f + .25f * s.v6 + .1f * s.v1 + 2 * s.m6) /
                sqrtf((1 + s.last / (8 * H)) * (1 + s.first / (20 * H)));
      if (s.v + s.f + s.m <= 7) rare.emplace_back(z, i);
      if (g > .071f)
        local.emplace_back((.7f + s.heat + 2 * s.m1 + .7f * s.f1) * g * g / sqrtf(1 + .1f * s.v7),
                           i);
    }
  }
  best(rare, 70);
  best(local, 130);
  int nr = 0, nl = 0;
  for (auto [s, i] : rare) {
    auto& a = get(items, i);
    a.rr = ++nr;
    a.rs = s;
  }
  for (auto [s, i] : local) {
    auto& a = get(items, i);
    a.lr = ++nl;
    a.ls = s;
  }
  unordered_set<int> taken;
  for (auto [s, i] : order) taken.insert(i);
  for (auto& entry : items) {
    auto& a = entry.second;
    if (taken.count(a.i)) continue;
    float w = rr(a.rr) * .68f + rr(a.lr) * .85f + 1.55f * rr(a.flow.rank);
    if (w > 0) geo.emplace_back(w, a.i);
  }
  best(geo, N - order.size());
  for (auto [s, i] : geo) order.emplace_back(0.f, i);
  vector<int> watches;
  int last_pref = 100000000, close_contact = 0, entered = 0, first_group = 0;
  for (auto& entry : mine) {
    int i = entry.first;
    if (i >= nc || M[i].mc != q.cat || M[i].region != q.reg) continue;
    auto& a = entry.second;
    first_group = max(first_group, a.first);
    if (a.f) last_pref = min(last_pref, a.fage);
    if (a.m && a.age <= D) close_contact++;
    if (a.first <= D) entered++;
    if (a.watch > 0) watches.push_back(a.watch);
  }
  sort(watches.begin(), watches.end());

  int n = 0;
  for (auto [priority, i] : order) {
    Candidate& c = items[i];
    auto it = mine.find(i);
    const Personal& p = it == mine.end() ? empty_p : it->second;
    auto tt = towns.find(M[i].loc);
    Town b = tt == towns.end() ? Town() : tt->second;
    const Stats& s = ix[i] < 0 ? empty_stats : market[ix[i]];
    out[n] = M[i].id;
    float* ptr = F + n * nf;
    auto add = [&](float a) { *ptr++ = a; };
    add(priority);
    add(n + 1);
    add(c.prank);
    add(c.alsrank);
    add(c.als);
    add(c.pop);
    add(p.age / H);
    add(p.v);
    add(p.f);
    add(p.fage / H);
    add((p.first - p.age) / H);
    add(p.recent);
    add(p.session);
    add(p.returns);
    add(__builtin_popcount(p.days));
    add(p.lastgap);
    add(p.watch);
    add(p.watchmax);
    add(p.watchn);
    add(p.watch / float(max(1, p.watchn)));
    add(p.longv);
    add(p.pause);
    add(p.f ? (p.fage - p.age) : -1);
    add(p.v / (1.f + gv));
    add(p.v / (1.f + s.v));
    add(p.age <= lastmsg && it != mine.end());
    add(vc);
    add(fc);
    add(mc);
    add(sessionviews);
    add(gv);
    add(gf);
    add(gm);
    add(gv6);
    add(gm6);
    add(towns.size());
    add(lastmsg / H);
    add((cutoff - q.at) / H);
    add(recent.size());
    add(group_size);
    add(saved_chat / (1.f + seen_chat));
    add(slow_chat / (1.f + seen_chat));
    add(gv / (1.f + vc));
    add(b.v);
    add(b.f);
    add(b.m);
    add(b.v6);
    add(b.last / H);
    add(M[i].loc == q.loc);
    add(b.v / (1.f + gv));
    add(b.m / (1.f + gm));
    add(b.v6 / (1.f + gv6));
    add(s.first / H);
    add(s.last / H);
    add(s.lastmsg / H);
    add(s.lastfav / H);
    add(s.v);
    add(s.f);
    add(s.m);
    add(s.v7);
    add(s.f7);
    add(s.m7);
    add(s.v1);
    add(s.f1);
    add(s.m1);
    add(s.v6);
    add(s.f6);
    add(s.m6);
    add(s.vh);
    add(s.vm);
    add(s.heat);
    add(s.buyers1);
    add(s.avgwatch / (1.f + s.watch));
    add((s.m + .5f) / (s.deg[2] + 10.f));
    add((s.f + .5f) / (s.deg[2] + 10.f));
    add((s.m1 + .15f) / (s.buyers1 + 5.f));
    add((s.v6 + 1.f) / (s.v1 + 4.f));
    add(s.first - (cutoff - q.at));
    add((s.m7 + .4f) / (s.v7 + 12.f));
    add(s.buyers1 / (1.f + s.deg[1]));
    float top = 0, tot = 0;
    for (int l = 0; l < 3; l++) {
      Vote& v = c.graph[l];
      float x = v.mass + 1e-7f;
      add(s.deg[l]);
      add(v.rank);
      add(v.count);
      add(v.mass);
      add(v.best);
      add(v.fav);
      add(v.chat);
      add(v.fresh);
      add(v.score);
      add(v.overlap);
      add(v.source);
      add(v.fromchat);
      add(v.count / (1.f + s.deg[l]));
      add(v.best / x);
      add(v.chat / x);
      add(v.fav / x);
      add(v.fresh / x);
      add(v.fromchat / x);
      add(v.score * sqrtf(1 + s.heat));
      add(v.mass / (1 + s.v));
      top = max(top, v.best);
      tot += v.mass;
    }
    add(top);
    add(tot);
    auto& f = c.flow;
    add(f.rank);
    add(f.rankscore);
    add(f.next);
    add(f.prev);
    add(f.fast);
    add(f.direct);
    add(f.after_chat);
    add(f.after_fav);
    add(f.origin);
    add(f.expect);
    add(f.support);
    add(f.maximum);
    add(f.today);
    add(f.nearby);
    add(f.cluster);
    add(f.hits);
    add(f.shortest);
    add(f.forward);
    add(f.follows);
    add(f.next / (f.next + f.prev + .0001f));
    add(f.follows / (s.deg[2] + 2.f));
    add(f.next / (.0001f + f.support));
    add(f.after_chat / (.0001f + f.next));
    add(c.rr);
    add(c.rs);
    add(c.lr);
    add(c.ls);
    int town = M[i].loc;
    float g = affinity(town);
    int cnt = supply[town];
    add(g);
    add(cnt);
    add(g / (cnt + 1));
    add(float(cnt) / (group_size + 1));
    add(g * c.graph[2].score);
    add(recent_heat);
    add(personal_heat);
    add(s.heat / (.1f + recent_heat));
    add(logf(1 + s.v) - personal_heat);
    add(s.first < cutoff - q.at);
    add(s.first < b.last);
    add(s.first < first_group);
    add(s.v1 / (.4f + min(24.f, s.first / H)));
    add(s.heat / (1 + s.v));
    add(close_contact);
    add(entered);
    add(first_group / H);
    add(last_pref / H);
    add(p.watch > 0
            ? float(upper_bound(watches.begin(), watches.end(), p.watch) - watches.begin()) /
                  (watches.size() + .01f)
            : 0);
    add(p.watch / (1.f + s.avgwatch / (1.f + s.watch)));
    add(p.age <= last_pref && it != mine.end());
    add(p.age <= cutoff - q.at && it != mine.end());
    add(p.age <= 1800);
    add(p.age <= D);
    add(p.first > p.age && p.first > D);
    add(min(24.f, s.first / H) - min(24.f, p.age / H));
    add(pending);
    add(p.v * 1.f / (1 + sessionviews));
    add(p.lastgap > 10);
    add(p.end);
    add(p.first_touch);
    add(p.ses);
    add(p.gap_end);
    add(p.adj);
    add(p.focus);
    add(p.last_focus);
    add(p.interrupt);
    add(p.resume);
    add(p.prev_chat);
    add(p.focus / (1.f + p.v));
    add(p.last_focus / (1.f + p.focus));
    add(p.pos > 0 && p.pos <= 3);

    if (ptr - F - n * nf != nf) return -int(ptr - F - n * nf);
    ++n;
  }
  return n;
}
extern "C" void batch(int n, const Request* q, const int* als, const float* val, const int* lens,
                      int* rows, int* ids, float* F, int nf, int nt) {
  vector<thread> threads;
  for (int k = 0; k < nt; k++)
    threads.emplace_back([&, k]() {
      for (int j = k; j < n; j += nt)
        rows[j] = one(q[j], als + j * 100, val + j * 100, lens[j], ids + j * N,
                      F + size_t(j) * N * nf, nf);
    });
  for (auto& th : threads) th.join();
}
extern "C" void release_all() {
  item = Dict{};
  user = Dict{};
  vector<Event>().swap(E);
  vector<Meta>().swap(M);
  vector<Edge>().swap(edges);
  vector<Stats>().swap(market);
  VI().swap(up);
  VI().swap(beginU);
  VI().swap(ix);
  groups.clear();
  groups.rehash(0);
}
