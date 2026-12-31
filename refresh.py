#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""refresh.py - rebuild football-app.html with fresh team ratings.

What it does:
  1. downloads the latest season CSVs from football-data.co.uk (no API key)
  2. refits the same Dixon-Coles model the backtest used, with the same
     time-decay xi and ridge penalty that the backtest selected per league
  3. rewrites football-app.html with the new ratings and parameters

Needs python3 + numpy + scipy and internet access to football-data.co.uk.

    python3 refresh.py                      # download, refit, rewrite
    python3 refresh.py --no-download        # refit from the CSVs already in ./data
    python3 refresh.py --as-of 2026-12-21   # only matches before this date
    python3 refresh.py --as-of E0=2026-12-21,D1=2026-12-20,SP1=2026-12-21
                                            # rebuild exactly as the packaged ratings
    python3 refresh.py --out /path/app.html # write somewhere else

Leagues: E0 Premier League, D1 Bundesliga, SP1 La Liga.
The app is one offline HTML file; this script is the only thing that needs
Python. Nothing here places bets or fetches odds - it only reads results.
"""
import argparse
import csv
import datetime as dt
import json
import os
import subprocess

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')
BASE = 'https://www.football-data.co.uk/mmz4281/{season}/{league}.csv'
LEAGUES = ['E0', 'D1', 'SP1']
LEAGUE_AR = {'E0': 'الدوري الإنجليزي', 'D1': 'الدوري الألماني', 'SP1': 'الدوري الإسباني'}
# selected by the walk-forward backtest in results/metrics.json (hyper)
XI = {'E0': 0.0019, 'D1': 0.0027, 'SP1': 0.0}
RIDGE = {'E0': 4.0, 'D1': 8.0, 'SP1': 8.0}
MAXG = 10
# from the package's results/metrics.json: pooled 1X2 log loss on 4722 test matches
BACKTEST = {'n': 4722, 'model_ll': 0.9864, 'market_ll': 0.9637}

# Arabic display names. A team missing here still shows up in the app under its
# English name from football-data.co.uk - nothing is guessed.
TEAM_AR = {
    'Arsenal': 'أرسنال', 'Aston Villa': 'أستون فيلا', 'Bournemouth': 'بورنموث',
    'Brentford': 'برينتفورد', 'Brighton': 'برايتون', 'Burnley': 'بيرنلي',
    'Chelsea': 'تشيلسي', 'Coventry': 'كوفنتري', 'Crystal Palace': 'كريستال بالاس',
    'Everton': 'إيفرتون', 'Fulham': 'فولهام', 'Hull': 'هال سيتي',
    'Ipswich': 'إيبسويتش', 'Leeds': 'ليدز', 'Leicester': 'ليستر',
    'Liverpool': 'ليفربول', 'Luton': 'لوتون', 'Man City': 'مانشستر سيتي',
    'Man United': 'مانشستر يونايتد', 'Newcastle': 'نيوكاسل', 'Norwich': 'نورويتش',
    "Nott'm Forest": 'نوتنغهام فورست', 'Sheffield United': 'شيفيلد يونايتد',
    'Southampton': 'ساوثهامبتون', 'Sunderland': 'سندرلاند', 'Tottenham': 'توتنهام',
    'Watford': 'واتفورد', 'West Brom': 'وست بروميتش', 'West Ham': 'وست هام',
    'Wolves': 'وولفرهامبتون',
    'Augsburg': 'أوغسبورغ', 'Bayern Munich': 'بايرن ميونخ', 'Bielefeld': 'أرمينيا بيليفيلد',
    'Bochum': 'بوخوم', 'Darmstadt': 'دارمشتات', 'Dortmund': 'بوروسيا دورتموند',
    'Ein Frankfurt': 'آينتراخت فرانكفورت', 'Elversberg': 'إلفرسبيرغ', 'FC Koln': 'كولن',
    'Fortuna Dusseldorf': 'فورتونا دوسلدورف', 'Freiburg': 'فرايبورغ',
    'Greuther Furth': 'غرويتر فورت', 'Hamburg': 'هامبورغ', 'Heidenheim': 'هايدنهايم',
    'Hertha': 'هيرتا برلين', 'Hoffenheim': 'هوفنهايم', 'Holstein Kiel': 'هولشتاين كيل',
    'Leverkusen': 'باير ليفركوزن', "M'gladbach": 'بوروسيا مونشنغلادباخ', 'Mainz': 'ماينز',
    'Paderborn': 'بادربورن', 'RB Leipzig': 'لايبزيغ', 'Schalke 04': 'شالكه 04',
    'St Pauli': 'سانت باولي', 'Stuttgart': 'شتوتغارت', 'Union Berlin': 'يونيون برلين',
    'Werder Bremen': 'فيردر بريمن', 'Wolfsburg': 'فولفسبورغ',
    'Alaves': 'ألافيس', 'Almeria': 'ألميريا', 'Ath Bilbao': 'أتلتيك بيلباو',
    'Ath Madrid': 'أتلتيكو مدريد', 'Barcelona': 'برشلونة', 'Betis': 'ريال بيتيس',
    'Cadiz': 'قادش', 'Celta': 'سيلتا فيغو', 'Eibar': 'إيبار', 'Elche': 'إلتشي',
    'Espanol': 'إسبانيول', 'Getafe': 'خيتافي', 'Girona': 'جيرونا', 'Granada': 'غرناطة',
    'Huesca': 'هويسكا', 'La Coruna': 'ديبورتيفو لاكورونيا', 'Las Palmas': 'لاس بالماس',
    'Leganes': 'ليغانيس', 'Levante': 'ليفانتي', 'Malaga': 'مالقا', 'Mallorca': 'مايوركا',
    'Osasuna': 'أوساسونا', 'Oviedo': 'ريال أوفييدو', 'Real Madrid': 'ريال مدريد',
    'Santander': 'راسينغ سانتاندير', 'Sevilla': 'إشبيلية', 'Sociedad': 'ريال سوسيداد',
    'Valencia': 'فالنسيا', 'Valladolid': 'بلد الوليد', 'Vallecano': 'رايو فايكانو',
    'Villarreal': 'فياريال',
}


# ---------------------------------------------------------------- data ------
def season_codes(today=None):
    """Season codes like '2627' for every season from 2019/20 to the current one."""
    today = today or dt.date.today()
    start = today.year if today.month >= 7 else today.year - 1
    return ['%02d%02d' % (y % 100, (y + 1) % 100) for y in range(2019, start + 1)]


def download(seasons):
    os.makedirs(DATA_DIR, exist_ok=True)
    for s in seasons:
        for lg in LEAGUES:
            out = os.path.join(DATA_DIR, '%s_%s.csv' % (lg, s))
            subprocess.run(['curl', '-sSL', '-m', '60', '-o', out,
                            BASE.format(season=s, league=lg)], check=False)
            ok = (os.path.exists(out)
                  and open(out, encoding='utf-8-sig', errors='replace').readline().startswith('Div'))
            if not ok:
                if os.path.exists(out):
                    os.remove(out)
                print('  %s %s: no file (season not published)' % (lg, s))


def _num(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def load_league(lg, seasons):
    """(date, home, away, goals_home, goals_away) rows for one league."""
    rows = []
    for s in seasons:
        path = os.path.join(DATA_DIR, '%s_%s.csv' % (lg, s))
        if not os.path.exists(path):
            continue
        with open(path, encoding='utf-8-sig', errors='replace', newline='') as f:
            for r in csv.DictReader(f):
                d = r.get('Date') or ''
                gh, ga = _num(r.get('FTHG')), _num(r.get('FTAG'))
                h, a = (r.get('HomeTeam') or '').strip(), (r.get('AwayTeam') or '').strip()
                if not (d and h and a) or gh is None or ga is None:
                    continue
                try:
                    date = dt.datetime.strptime(d, '%d/%m/%Y').date()
                except ValueError:
                    continue
                rows.append((date, h, a, gh, ga))
    rows.sort(key=lambda x: (x[0], x[1]))
    return rows


# --------------------------------------------------------------- model ------
def fit(gh, ga, ih, ia, w, n, ridge):
    """Dixon-Coles fit, identical to the package's dc_model.fit."""
    def unpack(x):
        att, dfn = x[:n] - x[:n].mean(), x[n:2 * n] - x[n:2 * n].mean()
        return att, dfn, x[2 * n], x[2 * n + 1], x[2 * n + 2]

    def nll_grad(x):
        att0, dfn0 = x[:n], x[n:2 * n]
        mu0, home, rho = x[2 * n], x[2 * n + 1], x[2 * n + 2]
        att, dfn = att0 - att0.mean(), dfn0 - dfn0.mean()
        lam = np.exp(mu0 + att[ih] + dfn[ia] + home)
        mu = np.exp(mu0 + att[ia] + dfn[ih])
        m00 = (gh == 0) & (ga == 0)
        m01 = (gh == 0) & (ga == 1)
        m10 = (gh == 1) & (ga == 0)
        m11 = (gh == 1) & (ga == 1)
        tau = np.ones_like(lam)
        tau[m00] = 1.0 - lam[m00] * mu[m00] * rho
        tau[m01] = 1.0 + lam[m01] * rho
        tau[m10] = 1.0 + mu[m10] * rho
        tau[m11] = 1.0 - rho
        tau = np.clip(tau, 1e-10, None)
        ll = w * (gh * np.log(lam) - lam + ga * np.log(mu) - mu) + w * np.log(tau)
        pen = 0.5 * ridge * (np.sum(att ** 2) + np.sum(dfn ** 2))
        nll = -(ll.sum() - pen)
        dl = w * (gh / lam - 1.0)
        dm = w * (ga / mu - 1.0)
        dl[m00] += -w[m00] * mu[m00] * rho / tau[m00]
        dl[m01] += w[m01] * rho / tau[m01]
        dm[m00] += -w[m00] * lam[m00] * rho / tau[m00]
        dm[m10] += w[m10] * rho / tau[m10]
        dr = np.zeros_like(lam)
        dr[m00] = -lam[m00] * mu[m00]
        dr[m01] = lam[m01]
        dr[m10] = mu[m10]
        dr[m11] = -1.0
        g_rho = (w * dr / tau).sum()
        g_att = (np.bincount(ih, weights=dl * lam, minlength=n)
                 + np.bincount(ia, weights=dm * mu, minlength=n) - ridge * att)
        g_dfn = (np.bincount(ia, weights=dl * lam, minlength=n)
                 + np.bincount(ih, weights=dm * mu, minlength=n) - ridge * dfn)
        g_mu0 = (dl * lam).sum() + (dm * mu).sum()
        g_home = (dl * lam).sum()
        grad = -np.concatenate([g_att - g_att.mean(), g_dfn - g_dfn.mean(),
                                [g_mu0, g_home, g_rho]])
        return nll, grad

    x0 = np.zeros(2 * n + 3)
    x0[2 * n], x0[2 * n + 1], x0[2 * n + 2] = np.log(1.35), 0.25, -0.05
    bounds = [(-3.0, 3.0)] * (2 * n) + [(-1.0, 1.5), (-1.0, 2.0), (-0.20, 0.20)]
    res = minimize(nll_grad, x0, jac=True, method='L-BFGS-B', bounds=bounds,
                   options={'maxiter': 400})
    att, dfn, mu0, home, rho = unpack(res.x)
    return {'attack': att, 'defence': dfn, 'mu0': float(mu0),
            'home': float(home), 'rho': float(rho)}


def build_league(lg, seasons, as_of=None):
    rows = load_league(lg, seasons)
    if as_of is not None:
        rows = [r for r in rows if r[0] < as_of]
    if len(rows) < 200:
        return None
    teams = sorted({r[1] for r in rows} | {r[2] for r in rows})
    ti = {t: i for i, t in enumerate(teams)}
    dates = np.array([r[0].toordinal() for r in rows], dtype=float)
    gh = np.array([r[3] for r in rows])
    ga = np.array([r[4] for r in rows])
    ih = np.array([ti[r[1]] for r in rows])
    ia = np.array([ti[r[2]] for r in rows])
    w = np.exp(-XI[lg] * (dates.max() - dates))
    p = fit(gh, ga, ih, ia, w, len(teams), RIDGE[lg])
    played = np.zeros(len(teams), dtype=int)
    for i in ih:
        played[i] += 1
    for i in ia:
        played[i] += 1
    as_of_date = dt.date.fromordinal(int(dates.max()))
    teams_out = [{'t': t, 'ar': TEAM_AR.get(t, ''), 'lg': lg, 'i': i,
                  'a': round(float(p['attack'][i]), 6),
                  'd': round(float(p['defence'][i]), 6),
                  'n': int(played[i])} for t, i in ti.items()]

    # results for the reasoning panel: current season + the one before it
    def _sstart(code):
        return dt.date(2000 + int(code[:2]), 7, 1)
    sstarts = sorted((_sstart(s), s) for s in seasons)
    order = [code for _, code in sstarts]

    def _season_of(d):
        cur = order[0]
        for st, code in sstarts:
            if d >= st:
                cur = code
        return cur

    tagged = [(r, _season_of(r[0])) for r in rows]
    cur_code = tagged[-1][1] if tagged else order[-1]
    keep = set(order[max(0, order.index(cur_code) - 1):])
    ep = dt.date(1970, 1, 1)
    match_rows = [[(r[0] - ep).days, ti[r[1]], ti[r[2]], int(r[3]), int(r[4])]
                  for r, c in tagged if c in keep]
    season_day = (sstarts[order.index(cur_code)][0] - ep).days

    return {'teams': teams_out,
            'league': {'name': LEAGUE_AR[lg], 'mu0': round(p['mu0'], 6),
                       'home': round(p['home'], 6), 'rho': round(p['rho'], 6),
                       'as_of': as_of_date.isoformat(), 'xi': XI[lg], 'ridge': RIDGE[lg],
                       'matches': int(len(rows)), 'ss': season_day, 'm': match_rows}}


# ----------------------------------------------------------------- html -----
TEMPLATE = r'''<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>توقع الماتش</title>
<style>
  :root{--bg:#f4f5f7;--card:#fff;--ink:#15181d;--mut:#6b7280;--line:#e3e6ea;
        --acc:#0f766e;--acc-soft:#e6f4f1;--warn:#8a5a00;--warn-bg:#fff7e6}
  *{box-sizing:border-box}
  html,body{margin:0;padding:0}
  body{background:var(--bg);color:var(--ink);line-height:1.65;-webkit-text-size-adjust:100%;
       font-family:system-ui,-apple-system,"Segoe UI",Tahoma,"Noto Naskh Arabic",sans-serif}
  .wrap{max-width:640px;margin:0 auto;padding:18px 14px 44px}
  h1{font-size:21px;margin:2px 0 6px}
  .sub{color:var(--mut);font-size:13px;margin:0 0 16px}
  .card{background:var(--card);border:1px solid var(--line);border-radius:14px;
        padding:14px;margin:0 0 12px}
  label{display:block;font-size:14px;font-weight:600;margin:0 0 6px}
  .field{margin:0 0 14px}
  input[type=text],input[type=date]{width:100%;font:inherit;font-size:16px;padding:11px 12px;
        border:1px solid var(--line);border-radius:10px;background:#fbfbfc;color:inherit}
  input:focus{outline:2px solid var(--acc-soft);border-color:var(--acc)}
  .combo{position:relative}
  .opts{position:absolute;z-index:20;inset-inline:0;top:calc(100% + 4px);max-height:270px;
        overflow:auto;margin:0;padding:4px;list-style:none;background:#fff;border:1px solid var(--line);
        border-radius:10px;box-shadow:0 10px 26px rgba(0,0,0,.12)}
  .opts li{padding:10px;border-radius:8px;cursor:pointer;font-size:15px;display:flex;
           justify-content:space-between;align-items:baseline;gap:10px}
  .opts li:hover,.opts li.on{background:var(--acc-soft)}
  .opts .en{color:var(--mut);font-size:12px;direction:ltr;white-space:nowrap}
  .opts li.none{color:var(--mut);font-size:13px;cursor:default;line-height:1.5}
  .opts li.none:hover{background:none}
  .picked{font-size:13px;color:var(--acc);margin-top:6px;min-height:18px}
  .go{width:100%;font:inherit;font-size:17px;font-weight:700;padding:14px;border:0;
      border-radius:12px;background:var(--acc);color:#fff;margin-top:2px}
  .go:active{opacity:.85}
  h2{font-size:15px;margin:0 0 10px;color:var(--mut);font-weight:600}
  .head{font-size:18px;font-weight:700;margin:0 0 2px}
  .meta{font-size:13px;color:var(--mut);margin:0 0 14px}
  .row{display:grid;grid-template-columns:minmax(88px,40%) 1fr 50px;gap:10px;align-items:center;margin:0 0 8px}
  .row .k{font-size:14px}
  .row .v{font-size:15px;font-weight:700;text-align:left}
  .bar{height:10px;border-radius:6px;background:#eceef1;overflow:hidden}
  .bar span{display:block;height:100%;background:var(--acc);border-radius:6px}
  .chips{display:flex;gap:8px;flex-wrap:wrap}
  .chip{border:1px solid var(--line);border-radius:12px;padding:8px 12px;background:#fbfbfc;
        text-align:center;min-width:84px}
  .chip b{display:block;font-size:19px;letter-spacing:.5px}
  .chip span{font-size:12px;color:var(--mut)}
  .two{display:grid;grid-template-columns:1fr 1fr;gap:10px}
  .box{border:1px solid var(--line);border-radius:12px;padding:10px 12px;background:#fbfbfc}
  .box .t{font-size:13px;color:var(--mut);margin:0 0 4px}
  .box .n{font-size:17px;font-weight:700;margin:0}
  .box .s{font-size:12px;color:var(--mut);margin:2px 0 0}
  .xg{display:flex;gap:10px;margin:12px 0 0}
  .xg div{flex:1;text-align:center;border:1px solid var(--line);border-radius:12px;padding:8px}
  .xg b{display:block;font-size:19px}
  .xg span{font-size:12px;color:var(--mut)}
  .note{font-size:13px;margin:12px 0 0;padding:10px 12px;border-radius:10px;
        background:var(--warn-bg);color:var(--warn)}
  .conf{font-size:13px;color:var(--ink);margin:12px 0 0;padding:10px 12px;border-radius:10px;
        background:var(--acc-soft)}
  .dis{font-size:12px;color:var(--mut);line-height:1.7}
  .dis b{color:var(--ink)}
  .err{font-size:14px;padding:12px;border-radius:10px;background:var(--warn-bg);color:var(--warn)}
  /* --- لوحة خطوات الحساب --- */
  .think .tk{display:flex;align-items:center;gap:9px;font-size:15px;font-weight:700;margin:0 0 4px}
  .think .tk i{width:9px;height:9px;border-radius:50%;background:var(--acc);
               box-shadow:0 0 0 4px var(--acc-soft);display:inline-block;flex:0 0 auto}
  .think .tsub{font-size:12.5px;color:var(--mut);margin:0 0 14px;line-height:1.6}
  ol.steps{list-style:none;margin:0;padding:0}
  ol.steps li{position:relative;padding:0 24px 13px 0;opacity:0;transform:translateY(4px);
              animation:stepIn .26s ease forwards}
  ol.steps li:before{content:'';position:absolute;right:5px;top:6px;width:8px;height:8px;
              border-radius:50%;background:var(--acc);border:2px solid var(--acc-soft)}
  ol.steps li:after{content:'';position:absolute;right:10px;top:18px;bottom:0;width:1px;
              background:var(--line)}
  ol.steps li:last-child{padding-bottom:0}
  ol.steps li:last-child:after{display:none}
  ol.steps .st{font-size:14px;font-weight:700;margin:0 0 3px}
  ol.steps .sd{font-size:13px;color:var(--mut);line-height:1.65}
  ol.steps .sd b{color:var(--ink);font-weight:700}
  .tag{font-size:11px;color:var(--warn);background:var(--warn-bg);border-radius:6px;
       padding:1px 6px;margin-inline-start:6px;font-weight:600;white-space:nowrap}
  .res{opacity:0;transition:opacity .25s ease}
  .res.on{opacity:1}
  @keyframes stepIn{to{opacity:1;transform:none}}
  [hidden]{display:none !important}
</style>
</head>
<body>
<div class="wrap">
  <h1>توقع الماتش</h1>
  <p class="sub">نموذج إحصائي (Dixon-Coles) مبني على نتائج الدوريات: إنجلترا، ألمانيا، إسبانيا.</p>

  <form class="card" id="form" autocomplete="off">
    <div class="field combo" id="homeWrap">
      <label for="homeIn">الفريق المضيف (يلعب في داره)</label>
      <input type="text" id="homeIn" placeholder="ابحث عن الفريق..." inputmode="search">
      <ul class="opts" id="homeOpts" hidden></ul>
      <div class="picked" id="homePick"></div>
    </div>
    <div class="field combo" id="awayWrap">
      <label for="awayIn">الفريق الضيف</label>
      <input type="text" id="awayIn" placeholder="ابحث عن الفريق..." inputmode="search">
      <ul class="opts" id="awayOpts" hidden></ul>
      <div class="picked" id="awayPick"></div>
    </div>
    <div class="field">
      <label for="dateIn">تاريخ الماتش</label>
      <input type="date" id="dateIn">
      <div class="picked" id="dateHint"></div>
    </div>
    <button class="go" type="submit">احسب التوقع</button>
  </form>

  <div id="out"></div>

  <div class="card dis" id="dis"></div>
</div>

<script id="engine">
const DATA = __DATA_JSON__;
const MAXG = 10;
const FACT = [1,1,2,6,24,120,720,5040,40320,362880,3628800];

function pois(k, l){ return Math.exp(-l + k*Math.log(l) - Math.log(FACT[k])); }

/* Dixon-Coles score matrix, same maths as the Python model:
   lam = exp(mu0 + att_home + def_away + home), mu = exp(mu0 + att_away + def_home),
   low-score correction (tau) on 0-0, 0-1, 1-0, 1-1, then normalise. */
function predict(home, away){
  const L = DATA.leagues[home.lg];
  const lam = Math.exp(L.mu0 + home.a + away.d + L.home);
  const mu  = Math.exp(L.mu0 + away.a + home.d);
  const M = [], cells = [];
  let sum = 0;
  for (let i = 0; i <= MAXG; i++){
    M[i] = [];
    for (let j = 0; j <= MAXG; j++){
      let v = pois(i, lam) * pois(j, mu);
      if (i === 0 && j === 0) v *= 1 - lam*mu*L.rho;
      else if (i === 0 && j === 1) v *= 1 + lam*L.rho;
      else if (i === 1 && j === 0) v *= 1 + mu*L.rho;
      else if (i === 1 && j === 1) v *= 1 - L.rho;
      if (v < 0) v = 0;
      M[i][j] = v; sum += v;
    }
  }
  let pH = 0, pD = 0, pA = 0, over = 0, btts = 0;
  for (let i = 0; i <= MAXG; i++){
    for (let j = 0; j <= MAXG; j++){
      const p = M[i][j] / sum;
      if (i > j) pH += p; else if (i === j) pD += p; else pA += p;
      if (i + j >= 3) over += p;
      if (i >= 1 && j >= 1) btts += p;
      cells.push([i, j, p]);
    }
  }
  const t = pH + pD + pA;
  cells.sort((x, y) => y[2] - x[2]);
  const all = cells.map(c => [c[0], c[1], c[2] / t]);
  return {pH: pH/t, pD: pD/t, pA: pA/t, over: over, under: 1 - over, btts: btts,
          lam: lam, mu: mu, scores: all.slice(0, 3), all: all};
}

function teamByName(name){
  const n = String(name || '').toLowerCase();
  return DATA.teams.find(x => x.t.toLowerCase() === n) ||
         DATA.teams.find(x => (x.ar && x.ar === name)) || null;
}
</script>

<script>
(function(){
  const $ = id => document.getElementById(id);
  const homeIn = $('homeIn'), awayIn = $('awayIn'), dateIn = $('dateIn');
  const state = {home: null, away: null};

  const label = t => t.ar || t.t;
  const leagueOf = t => (DATA.leagues[t.lg] || {}).name || t.lg;
  const PC = '٪';
  const MONTHS = ['يناير','فبراير','مارس','أبريل','ماي','يونيو',
                  'يوليوز','غشت','شتنبر','أكتوبر','نونبر','دجنبر'];
  const fmtDate = d => { const p = String(d).split('-'); return (+p[2]) + ' ' + MONTHS[+p[1]-1] + ' ' + p[0]; };

  function todayISO(){
    const d = new Date();
    return new Date(d.getTime() - d.getTimezoneOffset()*60000).toISOString().slice(0,10);
  }

  function norm(s){
    return String(s || '').toLowerCase()
      .replace(/[\u064B-\u0652\u0640]/g, '')   /* حركات وتطويل */
      .replace(/[أإآ]/g, 'ا').replace(/ى/g, 'ي').replace(/ة/g, 'ه')
      .replace(/[^a-z0-9\u0600-\u06FF ]/g, ' ')
      .replace(/\s+/g, ' ').trim();
  }

  function search(q){
    const nq = norm(q);
    if (!nq) return [];
    const out = [];
    for (const t of DATA.teams){
      const ar = norm(t.ar), en = norm(t.t);
      let score = -1;
      if (ar === nq || en === nq) score = 0;
      else if (ar.startsWith(nq) || en.startsWith(nq)) score = 1;
      else if (ar.includes(nq) || en.includes(nq)) score = 2;
      if (score >= 0) out.push([score, t]);
    }
    out.sort((x, y) => x[0] - y[0] || label(x[1]).localeCompare(label(y[1]), 'ar'));
    return out.slice(0, 9).map(x => x[1]);
  }

  function renderOpts(side){
    const inp = side === 'home' ? homeIn : awayIn;
    const ul  = side === 'home' ? $('homeOpts') : $('awayOpts');
    const res = search(inp.value);
    ul.innerHTML = '';
    if (!inp.value.trim()){ ul.hidden = true; return; }
    if (!res.length){
      const li = document.createElement('li');
      li.className = 'none';
      li.textContent = 'لا يوجد فريق بهذا الاسم. التطبيق يغطي دوريات إنجلترا وألمانيا وإسبانيا فقط.';
      ul.appendChild(li); ul.hidden = false; return;
    }
    for (const t of res){
      const li = document.createElement('li');
      li.innerHTML = '<span></span><span class="en"></span>';
      li.firstChild.textContent = label(t);
      li.lastChild.textContent = t.t + ' · ' + leagueOf(t);
      li.addEventListener('mousedown', ev => { ev.preventDefault(); choose(side, t); });
      li.addEventListener('touchstart', ev => { ev.preventDefault(); choose(side, t); }, {passive:false});
      ul.appendChild(li);
    }
    ul.hidden = false;
  }

  function choose(side, t){
    state[side] = t;
    const inp = side === 'home' ? homeIn : awayIn;
    const pk  = side === 'home' ? $('homePick') : $('awayPick');
    inp.value = label(t);
    pk.textContent = 'المختار: ' + label(t) + ' · ' + t.t + ' (' + leagueOf(t) + ')';
    (side === 'home' ? $('homeOpts') : $('awayOpts')).hidden = true;
    inp.blur();
  }

  ['home','away'].forEach(side => {
    const inp = side === 'home' ? homeIn : awayIn;
    inp.addEventListener('input', () => { state[side] = null;
      (side === 'home' ? $('homePick') : $('awayPick')).textContent = '';
      renderOpts(side); });
    inp.addEventListener('focus', () => renderOpts(side));
    inp.addEventListener('blur', () => setTimeout(() => {
      (side === 'home' ? $('homeOpts') : $('awayOpts')).hidden = true; }, 140));
  });

  function pct3(p){
    const raw = p.map(x => x*100);
    const fl = raw.map(Math.floor);
    let rem = 100 - fl.reduce((s,x) => s + x, 0);
    const order = raw.map((x,i) => [x - fl[i], i]).sort((a,b) => b[0] - a[0]);
    for (let k = 0; k < rem; k++) fl[order[k % 3][1]]++;
    return fl;
  }
  const p1 = x => (Math.round(x*1000)/10).toFixed(1).replace('.0','') + PC;


  function showError(msg){
    $('out').innerHTML = '<div class="card"><div class="err">' + msg + '</div></div>';
  }

  /* ---------- لوحة خطوات الحساب ---------- */
  const TABLES = {}, BYIDX = {};
  for (const t of DATA.teams){ if (t.i != null){ (BYIDX[t.lg] = BYIDX[t.lg] || {})[t.i] = t; } }

  const dayDMY = d => { const x = new Date(d * 86400000), p = n => String(n).padStart(2, '0');
    return p(x.getUTCDate()) + '/' + p(x.getUTCMonth() + 1) + '/' + x.getUTCFullYear(); };
  const teamAt = (lg, i) => (BYIDX[lg] || {})[i] || null;
  const nameAt = (lg, i) => { const t = teamAt(lg, i); return t ? label(t) : '—'; };
  const matchesOf = lg => (DATA.leagues[lg] || {}).m || [];

  function tableOf(lg){
    if (TABLES[lg]) return TABLES[lg];
    const m = matchesOf(lg), ss = (DATA.leagues[lg] || {}).ss, t = {};
    const row = i => t[i] || (t[i] = {i: i, p: 0, w: 0, d: 0, l: 0, gf: 0, ga: 0, pts: 0});
    for (const x of m){
      if (ss != null && x[0] < ss) continue;
      const h = row(x[1]), a = row(x[2]);
      h.p++; a.p++;
      h.gf += x[3]; h.ga += x[4]; a.gf += x[4]; a.ga += x[3];
      if (x[3] > x[4]){ h.w++; h.pts += 3; a.l++; }
      else if (x[3] < x[4]){ a.w++; a.pts += 3; h.l++; }
      else { h.d++; a.d++; h.pts++; a.pts++; }
    }
    const arr = Object.keys(t).map(k => t[k]).sort((x, y) =>
      y.pts - x.pts || ((y.gf - y.ga) - (x.gf - x.ga)) || (y.gf - x.gf) || (x.i - y.i));
    arr.forEach((r, k) => { r.pos = k + 1; });
    TABLES[lg] = arr;
    return arr;
  }

  function formOf(lg, idx, n){
    const m = matchesOf(lg), out = [];
    for (let k = m.length - 1; k >= 0 && out.length < n; k--){
      const x = m[k];
      if (x[1] === idx) out.push({opp: x[2], gf: x[3], ga: x[4], home: true});
      else if (x[2] === idx) out.push({opp: x[1], gf: x[4], ga: x[3], home: false});
    }
    return out;
  }

  function h2hOf(lg, i, j, n){
    const m = matchesOf(lg), out = [];
    for (let k = m.length - 1; k >= 0 && out.length < n; k--){
      const x = m[k];
      if ((x[1] === i && x[2] === j) || (x[1] === j && x[2] === i)) out.push(x);
    }
    return out;
  }

  function simulateMatch(cells, n){
    const cum = []; let s = 0;
    for (const c of cells){ s += c[2]; cum.push(s); }
    let hw = 0, dr = 0, aw = 0; const tally = {};
    for (let k = 0; k < n; k++){
      const u = Math.random() * s;
      let lo = 0, hi = cum.length - 1;
      while (lo < hi){ const mid = (lo + hi) >> 1; if (cum[mid] < u) lo = mid + 1; else hi = mid; }
      const c = cells[lo];
      if (c[0] > c[1]) hw++; else if (c[0] === c[1]) dr++; else aw++;
      const key = c[0] + '-' + c[1];
      tally[key] = (tally[key] || 0) + 1;
    }
    let best = null;
    for (const k in tally) if (best === null || tally[k] > tally[best]) best = k;
    return {hw: hw, dr: dr, aw: aw, n: n, top: best, topN: best === null ? 0 : tally[best]};
  }

  function thinkSteps(h, a, date, r, L){
    const pc = x => Math.round(x * 100) + PC;
    const out = [];
    const lg = h.lg;

    out.push({t: 'تحميل الماتش',
      d: label(h) + ' × ' + label(a) + ' · ' + L.name + ' · ' + fmtDate(date) +
         '<br>التقييمات محسوبة من النتائج حتى <b>' + fmtDate(L.as_of) + '</b>، على ' +
         L.matches.toLocaleString('en') + ' ماتش.'});

    const tb = tableOf(lg);
    const line = t => {
      const row = tb.find(x => x.i === t.i);
      if (!row || !row.p) return label(t) + ': ماكاينش فالترتيب ديال هاد الموسم فالبيانات.';
      return label(t) + ': <b>' + row.pos + '</b> · ' + row.pts + ' نقطة ف ' + row.p +
             ' ماتش (' + row.w + 'ف ' + row.d + 'ت ' + row.l + 'خ)';
    };
    out.push({t: 'الترتيب <span class="tag">للمعلومات، ماشي مدخلة فالحساب</span>',
      d: line(h) + '<br>' + line(a)});

    const h2h = h2hOf(lg, h.i, a.i, 4);
    let hd;
    if (!h2h.length){
      hd = 'ماكاينش مواجهات بيناتهم فآخر موسمين فالبيانات.';
    } else {
      let wh = 0, wd = 0, wa = 0;
      for (const x of h2h){
        const hg = x[1] === h.i ? x[3] : x[4], ag = x[1] === h.i ? x[4] : x[3];
        if (hg > ag) wh++; else if (hg < ag) wa++; else wd++;
      }
      hd = 'من آخر ' + (h2h.length === 1 ? 'مواجهة وحدة' : h2h.length + ' مواجهات') +
           ': <b>' + wh + '</b> فوز ' + label(h) + '، ' +
           wd + ' تعادل، <b>' + wa + '</b> فوز ' + label(a) + '.<br>' +
           h2h.map(x => dayDMY(x[0]) + ': ' + nameAt(lg, x[1]) + ' <bdi dir="ltr">' + x[3] +
                   '-' + x[4] + '</bdi> ' + nameAt(lg, x[2])).join('<br>');
    }
    out.push({t: 'المواجهات المباشرة <span class="tag">للمعلومات، ماشي مدخلة فالحساب</span>', d: hd});

    const sg = v => '<bdi dir="ltr">' + (v > 0 ? '+' : '') + v.toFixed(2) + '</bdi>';
    out.push({t: 'القوة الهجومية والدفاعية',
      d: label(h) + ': هجوم <b>' + sg(h.a) + '</b> · دفاع <b>' + sg(h.d) + '</b><br>' +
         label(a) + ': هجوم <b>' + sg(a.a) + '</b> · دفاع <b>' + sg(a.d) + '</b><br>' +
         'الهجوم الموجب كيعني كيسجل أكثر من متوسط الدوري، والدفاع السالب كيعني كيستقبل أقل. ' +
         'منهم طلع: <b>' + r.lam.toFixed(2) + '</b> هدف متوقع لـ' + label(h) + ' و<b>' +
         r.mu.toFixed(2) + '</b> لـ' + label(a) + '.'});

    const fx = (t, arr) => {
      if (!arr.length) return label(t) + ': ماكاينش ماتشات كافية فالبيانات.';
      let pts = 0, gf = 0, ga = 0, str = '';
      for (const g of arr){
        gf += g.gf; ga += g.ga;
        if (g.gf > g.ga){ pts += 3; str += 'ف '; }
        else if (g.gf === g.ga){ pts += 1; str += 'ت '; }
        else str += 'خ ';
      }
      return label(t) + ': <b>' + pts + '/' + (arr.length * 3) + '</b> · ' + str.trim() +
             ' · ' + gf + ' هدف مسجل، ' + ga + ' متسجل عليه';
    };
    out.push({t: 'الديناميكية (آخر 5 ماتشات)',
      d: fx(h, formOf(lg, h.i, 5)) + '<br>' + fx(a, formOf(lg, a.i, 5)) +
         '<br>النموذج كيرجّح الماتشات الجديدة أكثر من القديمة (معامل التلاشي ' + L.xi + ')، ' +
         'فالفورم داخلة فالحساب غير بشكل غير مباشر.'});

    const sim = simulateMatch(r.all, 10000);
    out.push({t: 'محاكاة الماتش 10,000 مرة',
      d: 'جرّبنا الماتش 10,000 مرة انطلاقاً من نفس التوزيع: ' + label(h) + ' ربح ف <b>' +
         Math.round(sim.hw / sim.n * 100) + PC + '</b>، تعادل ' + Math.round(sim.dr / sim.n * 100) + PC +
         '، ' + label(a) + ' ربح ف <b>' + Math.round(sim.aw / sim.n * 100) + PC + '</b>. ' +
         'النتيجة اللي تكررت أكثر: <b>' + sim.top + '</b> (' +
         Math.round(sim.topN / sim.n * 100) + PC + ').'});

    const per = pct3([r.pH, r.pD, r.pA]);
    out.push({t: 'الاحتمالات والنتيجة الأقرب',
      d: 'فوز ' + label(h) + ' <b>' + per[0] + PC + '</b> · تعادل <b>' + per[1] + PC +
         '</b> · فوز ' + label(a) + ' <b>' + per[2] + PC + '</b>.<br>النتيجة الأقرب: <b><bdi dir="ltr">' +
         r.scores[0][0] + '-' + r.scores[0][1] + '</bdi></b> بـ' + p1(r.scores[0][2]) +
         '. هاد الأرقام هي الحساب المباشر للتوزيع، والمحاكاة كتعطيها ±1٪.'});

    const picks = [
      {k: 'فوز ' + label(h), p: r.pH, n: per[0]},
      {k: 'تعادل', p: r.pD, n: per[1]},
      {k: 'فوز ' + label(a), p: r.pA, n: per[2]}
    ].sort((x, y) => y.p - x.p);
    const dbl = [
      {k: label(h) + ' أو تعادل', p: r.pH + r.pD},
      {k: label(h) + ' أو ' + label(a), p: r.pH + r.pA},
      {k: 'تعادل أو ' + label(a), p: r.pD + r.pA}
    ].sort((x, y) => y.p - x.p);
    out.push({t: 'الثقة',
      d: 'الاختيار الأول: <b>' + picks[0].k + '</b> · الثقة <b>' + picks[0].n + PC +
         '</b>.<br>هاد الرقم هو نفس احتمال الاختيار الأول، ماشي رقم زايد عليه. ' +
         'أقوى اختيار مزدوج: ' + dbl[0].k + ' بـ' + Math.round(dbl[0].p * 100) + PC + '.<br>' +
         'حتى 60٪ كتعني أن 4 من 10 ماتشات بحال هادا كيخرجو عكس التوقع.'});

    return out;
  }

  let seq = 0;
  function playSteps(steps){
    const my = ++seq, ul = $('steps');
    if (!ul) return;
    ul.innerHTML = '';
    const step = k => {
      if (my !== seq) return;
      const s = steps[k], li = document.createElement('li');
      li.innerHTML = '<p class="st">' + s.t + '</p><p class="sd">' + s.d + '</p>';
      ul.appendChild(li);
      if (k + 1 < steps.length) setTimeout(() => step(k + 1), 95);
      else { const res = $('res'); if (res) res.classList.add('on'); }
    };
    step(0);
  }

  function run(){
    const h = state.home, a = state.away;
    if (!h || !a){ showError('اختر الفريقين من القائمة أولاً.'); return; }
    if (h.t === a.t){ showError('اختر فريقين مختلفين.'); return; }
    if (h.lg !== a.lg){
      showError('الفريقان من دوريين مختلفين. النموذج مُدرَّب على كل دوري على حدة، ' +
                'فلا يعطي توقعاً لمقابلة بين فريقين من دوريين مختلفين.');
      return;
    }
    const date = dateIn.value || todayISO();
    if (typeof showDate === 'function') showDate();
    const r = predict(h, a);
    const L = DATA.leagues[h.lg];
    const per = pct3([r.pH, r.pD, r.pA]);

    const row = (k, p) =>
      '<div class="row"><span class="k">' + k + '</span>' +
      '<span class="bar"><span style="width:' + Math.max(1, Math.round(p*100)) + '%"></span></span>' +
      '<span class="v">' + Math.round(p*100) + '%</span></div>';

    let html = '';
    html += '<div class="card">';
    html += '<p class="head">' + label(h) + ' <span style="color:#9aa1aa">×</span> ' + label(a) + '</p>';
    html += '<p class="meta">' + L.name + ' · ' + fmtDate(date) + '</p>';
    html += '<h2>احتمالات النتيجة (1X2)</h2>';
    html += '<div class="row"><span class="k">فوز ' + label(h) + '</span>' +
            '<span class="bar"><span style="width:' + Math.max(1, Math.round(r.pH*100)) + '%"></span></span>' +
            '<span class="v">' + per[0] + PC + '</span></div>';
    html += '<div class="row"><span class="k">تعادل</span>' +
            '<span class="bar"><span style="width:' + Math.max(1, Math.round(r.pD*100)) + '%"></span></span>' +
            '<span class="v">' + per[1] + PC + '</span></div>';
    html += '<div class="row"><span class="k">فوز ' + label(a) + '</span>' +
            '<span class="bar"><span style="width:' + Math.max(1, Math.round(r.pA*100)) + '%"></span></span>' +
            '<span class="v">' + per[2] + PC + '</span></div>';

    html += '<h2 style="margin-top:18px">أكثر ثلاث نتائج ترجيحاً</h2><div class="chips">';
    for (const s of r.scores){
      html += '<div class="chip"><b><bdi dir="ltr">' + s[0] + '-' + s[1] + '</bdi></b><span>' +
              p1(s[2]) + '</span></div>';
    }
    html += '</div>';

    html += '<div class="two" style="margin-top:16px">';
    html += '<div class="box"><p class="t">أكثر من 2.5 هدف</p><p class="n">' + Math.round(r.over*100) + PC + '</p>' +
            '<p class="s">أقل من 2.5: ' + (100 - Math.round(r.over*100)) + PC + '</p></div>';
    html += '<div class="box"><p class="t">الفريقان يسجلان</p><p class="n">' + Math.round(r.btts*100) + PC + '</p>' +
            '<p class="s">لا: ' + (100 - Math.round(r.btts*100)) + PC + '</p></div>';
    html += '</div>';

    html += '<div class="xg">';
    html += '<div><b>' + r.lam.toFixed(2) + '</b><span>أهداف ' + label(h) + '</span></div>';
    html += '<div><b>' + r.mu.toFixed(2) + '</b><span>أهداف ' + label(a) + '</span></div>';
    html += '<div><b>' + (r.lam + r.mu).toFixed(2) + '</b><span>المجموع المتوقع</span></div>';
    html += '</div>';

    const top = Math.max(r.pH, r.pD, r.pA);
    let conf;
    if (top >= 0.6) conf = 'الثقة: عالية نسبياً (أعلى احتمال ' + Math.round(top*100) + PC + ').';
    else if (top >= 0.45) conf = 'الثقة: متوسطة (أعلى احتمال ' + Math.round(top*100) + PC + ').';
    else conf = 'الثقة: ضعيفة (أعلى احتمال ' + Math.round(top*100) + PC + ' فقط، والماتش متقارب).';
    html += '<p class="conf">' + conf +
            ' الموديل في الاختبار كان أضعف من أسعار المراهنات، فهذا تقدير ماشي ضمانة.</p>';

    const notes = [];
    if (date > L.as_of){
      const dd = Math.round((new Date(date) - new Date(L.as_of)) / 86400000);
      if (dd > 14) notes.push('التقييمات محسوبة من النتائج حتى ' + fmtDate(L.as_of) + '، وهذا التاريخ بعدها بـ ' +
        dd + ' يوم. الماتشات الجديدة بعد هذا التاريخ غير مشمولة، فالتوقع أضعف.');
    }
    if (date < L.as_of){
      notes.push('هذا التاريخ قبل آخر تقييم (' + fmtDate(L.as_of) + ')، والتقييمات فيها نتائج لُعبت بعده. ' +
                 'استعمل هذا كتوقع، ماشي كاختبار نظيف للموديل.');
    }
    for (const t of [h, a]){
      if (t.n < 30) notes.push('تقييم ' + label(t) + ' مبني على ' + t.n + ' ماتش فقط في هذه البيانات، ' +
        'والنموذج يقرّبه من المتوسط، فثقته فيه أقل.');
    }
    if (notes.length) html += '<p class="note">' + notes.join(' ') + '</p>';
    html += '</div>';

    const steps = thinkSteps(h, a, date, r, L);
    $('out').innerHTML =
      '<div class="card think">' +
        '<p class="tk"><i></i>خطوات الحساب</p>' +
        '<p class="tsub">هادشي اللي كيدير الموديل قبل ما يعطيك التوقع. ماشي ذكاء اصطناعي كي«يفكر»: ' +
        'حساب على نتائج ماتشات حقيقية، وأي حد عندو نفس المعطيات كيوصل لنفس النتيجة.</p>' +
        '<ol class="steps" id="steps"></ol>' +
      '</div>' +
      '<div class="res" id="res">' + html + '</div>';
    playSteps(steps);
  }

  $('form').addEventListener('submit', ev => { ev.preventDefault(); run(); });

  /* رقم الهاتف: تعبئة مسبقة عبر الرابط، مثل ?home=Arsenal&away=Chelsea&date=2026-12-27 */
  const q = new URLSearchParams(location.search);
  if (q.get('home')){ const t = teamByName(q.get('home')); if (t) choose('home', t); }
  if (q.get('away')){ const t = teamByName(q.get('away')); if (t) choose('away', t); }
  dateIn.value = q.get('date') || todayISO();
  const showDate = () => { $('dateHint').textContent =
    dateIn.value ? 'التاريخ: ' + fmtDate(dateIn.value) : ''; };
  dateIn.addEventListener('change', showDate);
  dateIn.addEventListener('input', showDate);
  showDate();
  if (q.get('home') && q.get('away')) run();

  const B = DATA.backtest;
  $('dis').innerHTML =
    '<b>كن صريحاً مع نفسك:</b> هذه احتمالات نموذج إحصائي، ماشي تنبؤات مؤكدة. ' +
    'في الاختبار على ' + B.n.toLocaleString('en') + ' ماتش حقيقية، كان الموديل أضعف من أسعار المراهنات ' +
    '(لوغ-لوس ' + B.model_ll + ' مقابل ' + B.market_ll + ' لأسعار الإغلاق). ' +
    'يعني هو تقدير معقول للفرص، لكنه لا يهزم السوق ولا يضمن أي نتيجة. ' +
    'البيانات: football-data.co.uk. التقييمات محسوبة من النتائج حتى ' +
    fmtDate(Object.values(DATA.leagues).map(l => l.as_of).sort().pop()) + '.';
})();
</script>
</body>
</html>
'''


def main():
    ap = argparse.ArgumentParser(description='Rebuild football-app.html with fresh ratings.')
    ap.add_argument('--no-download', action='store_true', help='use the CSVs already in ./data')
    ap.add_argument('--as-of',
                    help='only use matches before this date: YYYY-MM-DD, '
                         'or per league E0=YYYY-MM-DD,D1=YYYY-MM-DD,SP1=YYYY-MM-DD')
    ap.add_argument('--out', default=os.path.join(HERE, 'football-app.html'))
    args = ap.parse_args()

    seasons = season_codes()
    if not args.no_download:
        print('downloading season CSVs:', ' '.join(seasons))
        download(seasons)
    as_of = {}
    if args.as_of:
        for part in args.as_of.split(','):
            part = part.strip()
            if '=' in part:
                k, v = part.split('=', 1)
                as_of[k.strip().upper()] = dt.date.fromisoformat(v.strip())
            else:
                as_of = {lg: dt.date.fromisoformat(part) for lg in LEAGUES}

    leagues, teams = {}, []
    for lg in LEAGUES:
        b = build_league(lg, seasons, as_of.get(lg))
        if b is None:
            print('%s: not enough matches, skipped' % lg)
            continue
        leagues[lg] = b['league']
        teams += b['teams']
        m = b['league']
        print('%s: %2d teams, %4d matches, ratings to %s, mu0=%.4f home=%.4f rho=%.4f'
              % (lg, len(b['teams']), m['matches'], m['as_of'], m['mu0'], m['home'], m['rho']))

    teams.sort(key=lambda t: (t['lg'], t['ar'] or t['t']))
    data = {'leagues': leagues, 'teams': teams, 'backtest': BACKTEST,
            'built': dt.datetime.now().strftime('%Y-%m-%d %H:%M')}
    html = TEMPLATE.replace('__DATA_JSON__', json.dumps(data, ensure_ascii=False))
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(html)
    print('wrote %s (%d KB, %d teams)' % (args.out, len(html.encode('utf-8')) // 1024, len(teams)))


if __name__ == '__main__':
    main()
