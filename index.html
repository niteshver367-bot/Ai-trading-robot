<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Live-Candle Auto-Refresh 25-Linked ML Robot</title>
  <style>
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #0b0e14; color: #f1f5f9; padding: 14px; }
    .header { display: flex; justify-content: space-between; align-items: center; padding-bottom: 12px; border-bottom: 1px solid #1e293b; }
    .title { font-size: 18px; font-weight: 700; color: #38bdf8; }
    .scan-btn { background: #2563eb; color: #fff; border: none; padding: 10px 14px; border-radius: 8px; font-weight: 600; font-size: 13px; cursor: pointer; }
    .stats-bar { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin: 12px 0; }
    .stat-card { background: #131822; border: 1px solid #1e293b; border-radius: 10px; padding: 10px 6px; text-align: center; }
    .stat-num { font-size: 16px; font-weight: 700; color: #34d399; }
    .stat-lbl { font-size: 11px; color: #94a3b8; margin-top: 3px; }
    .learn-box { background: #131822; border: 1px solid #1e293b; border-radius: 10px; padding: 12px; margin: 12px 0; }
    .learn-title { font-size: 13px; font-weight: 600; color: #fbbf24; margin-bottom: 8px; }
    .input-row { display: flex; gap: 8px; }
    input { flex: 1; background: #0b0e14; border: 1px solid #334155; color: #fff; padding: 8px 10px; border-radius: 6px; font-size: 13px; }
    .learn-btn { background: #059669; color: #fff; border: none; padding: 8px 12px; border-radius: 6px; font-weight: 600; font-size: 13px; cursor: pointer; }
    .live-banner { background: #052e16; border: 1px solid #22c55e; border-radius: 10px; padding: 10px 12px; margin: 12px 0; text-align: center; font-size: 13px; font-weight: 600; color: #4ade80; }
    .status { font-size: 12px; color: #94a3b8; margin: 8px 0; }
    .card { background: #131822; border: 1px solid #1e293b; border-radius: 12px; padding: 14px; margin-bottom: 14px; }
    .card-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
    .symbol { font-size: 16px; font-weight: 700; }
    .live-pill { font-size: 11px; background: #0f172a; color: #38bdf8; border: 1px solid #0284c7; padding: 2px 7px; border-radius: 5px; margin-left: 6px; font-weight: 700; }
    .badge-long { background: #064e3b; color: #34d399; padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 12px; }
    .badge-short { background: #7f1d1d; color: #f87171; padding: 4px 10px; border-radius: 6px; font-weight: 700; font-size: 12px; }
    .tags-row { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; }
    .strat-tag { background: #1e293b; color: #fbbf24; border: 1px solid #334155; padding: 3px 8px; border-radius: 5px; font-size: 11px; font-weight: 600; }
    .chart-box { background: #090d16; border: 1px solid #1e293b; border-radius: 8px; padding: 6px; margin-bottom: 8px; }
    .chart-legend { display: flex; justify-content: space-between; font-size: 10px; color: #94a3b8; margin-top: 4px; padding: 0 4px; }
    .mark-details { font-size: 11px; color: #cbd5e1; background: #0b1120; padding: 8px; border-radius: 6px; border-left: 3px solid #eab308; margin-bottom: 8px; line-height: 1.45; }
    .profit-bar { display: flex; justify-content: space-between; font-size: 11.5px; background: #052e16; color: #4ade80; padding: 7px 9px; border-radius: 6px; margin-bottom: 6px; border: 1px solid #166534; font-weight: 600; }
    .time-bar { display: flex; justify-content: space-between; font-size: 11px; color: #38bdf8; background: #0f172a; padding: 6px 8px; border-radius: 6px; margin-bottom: 6px; border: 1px solid #1e293b; }
    .tf-strip { font-size: 11px; color: #cbd5e1; background: #0f172a; padding: 6px 8px; border-radius: 6px; margin-bottom: 8px; line-height: 1.4; }
    .verdict { font-size: 12px; color: #e2e8f0; margin-bottom: 10px; background: #0f172a; padding: 9px; border-radius: 6px; border-left: 3px solid #38bdf8; white-space: pre-line; line-height: 1.45; }
    .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; font-size: 13px; }
    .box { background: #0f131c; padding: 8px; border-radius: 8px; }
    .label { color: #64748b; font-size: 11px; }
    .val { font-weight: 600; margin-top: 2px; }
    .inr { font-size: 11px; color: #94a3b8; margin-top: 2px; }
  </style>
</head>
<body>
  <div class="header">
    <div class="title">👑 Full-Decision ML Robot</div>
    <button id="scanBtn" class="scan-btn" onclick="pollMLServer(true)">ML Live Scan</button>
  </div>

  <div class="stats-bar">
    <div class="stat-card">
      <div id="vidWatched" class="stat-num">0</div>
      <div class="stat-lbl">📺 Videos Dekhi</div>
    </div>
    <div class="stat-card">
      <div id="chartsRead" class="stat-num">0</div>
      <div class="stat-lbl">📊 Purane Charts Padhe</div>
    </div>
    <div class="stat-card">
      <div id="stratCount" class="stat-num">0</div>
      <div class="stat-lbl">🧠 Saved Strategies</div>
    </div>
  </div>

  <div class="learn-box">
    <div class="learn-title">🤖 24/7 YouTube Auto-Learner (Khud + Manual Link)</div>
    <div class="input-row">
      <input id="ytUrl" type="text" placeholder="YouTube Channel ya Video link dalein..." />
      <button id="learnBtn" class="learn-btn" onclick="startAutoLearn()">Auto Seekho</button>
    </div>
    <div id="learnStatus" style="font-size:12px; color:#34d399; margin-top:8px;"></div>
  </div>

  <div class="live-banner" id="mlStatusMsg">⚡ Live Chart Auto-Refresh & 25-ML Active!</div>
  <div id="status" class="status"></div>
  <div id="signalsList"></div>

  <script>
    const BASE_URL = ["https://", "ai-trading-robot-3dsx.", "onrender.com"].join("");
    const urlInput = document.getElementById("ytUrl");

    // Clear any old non-YouTube saved link automatically
    const savedLink = localStorage.getItem("active_channel_link") || "";
    if (savedLink && (savedLink.includes("youtube.com") || savedLink.includes("youtu.be"))) {
      urlInput.value = savedLink;
    } else {
      localStorage.removeItem("active_channel_link");
    }

    function renderMarkedChart(s) {
      const candles = s.chart_candles || [];
      if (candles.length === 0) return "";
      const W = 320, H = 165;
      const allVals = candles.flatMap(c => [c.h, c.l]).concat([s.entry, s.stop_loss, s.target]);
      const minP = Math.min(...allVals);
      const maxP = Math.max(...allVals);
      const range = (maxP - minP) || 0.0001;
      const getY = (p) => H - 16 - ((p - minP) / range) * (H - 32);

      const yEntry = getY(s.entry);
      const ySL = getY(s.stop_loss);
      const yTgt = getY(s.target);
      const ySup = getY(s.support || minP);
      const yRes = getY(s.resistance || maxP);
      const liveP = s.live_price || candles[candles.length - 1].c;
      const yLive = getY(liveP);

      const chartRight = W - 54;
      const step = (chartRight - 8) / candles.length;
      let candleSvg = "";
      let emaPoints = [];
      let sweepMarker = "";
      let bosTag = "";

      candles.forEach((c, i) => {
        const x = 8 + i * step;
        const cx = x + step * 0.35;
        const isGreen = c.c >= c.o;
        const isLastLive = (i === candles.length - 1);
        const col = isLastLive ? (isGreen ? "#4ade80" : "#fb7185") : (isGreen ? "#22c55e" : "#ef4444");
        const yHigh = getY(c.h);
        const yLow = getY(c.l);
        const yTop = getY(Math.max(c.o, c.c));
        const yBot = getY(Math.min(c.o, c.c));
        const bodyH = Math.max(2, yBot - yTop);

        candleSvg += `<line x1="${cx}" y1="${yHigh}" x2="${cx}" y2="${yLow}" stroke="${col}" stroke-width="${isLastLive ? '1.6' : '1'}"/>`;
        candleSvg += `<rect x="${x}" y="${yTop}" width="${Math.max(3, step*0.72)}" height="${bodyH}" fill="${col}" ${isLastLive ? 'stroke="#ffffff" stroke-width="0.6"' : ''}/>`;

        if (c.e) {
          emaPoints.push(`${cx},${getY(c.e)}`);
        }
        if (s.sweep_idx === i) {
          const markY = s.side === "LONG" ? yLow + 6 : yHigh - 6;
          sweepMarker = `<circle cx="${cx}" cy="${markY}" r="5" fill="none" stroke="#fbbf24" stroke-width="1.5"/>
                         <text x="${cx - 12}" y="${markY + (s.side === 'LONG' ? 10 : -7)}" fill="#fbbf24" font-size="7" font-weight="bold">SWEEP</text>`;
        }
        if (i === candles.length - 3 && s.has_bos) {
          const bosY = s.side === "LONG" ? yHigh - 6 : yLow + 10;
          bosTag = `<text x="${cx - 10}" y="${bosY}" fill="#38bdf8" font-size="7.5" font-weight="bold">BOS ⚡</text>`;
        }
      });

      let trendlineSvg = "";
      if (s.trendline) {
        const tx1 = 8 + s.trendline.i1 * step + step * 0.35;
        const ty1 = getY(s.trendline.v1);
        const tx2 = 8 + s.trendline.i2 * step + step * 0.35;
        const ty2 = getY(s.trendline.v2);
        trendlineSvg = `<line x1="${tx1}" y1="${ty1}" x2="${tx2}" y2="${ty2}" stroke="#06b6d4" stroke-width="1.5" stroke-dasharray="3,2"/>`;
      }

      const rrX = chartRight - 36;
      const rrW = 36;
      const profTop = Math.min(yEntry, yTgt);
      const profH = Math.abs(yTgt - yEntry);
      const lossTop = Math.min(yEntry, ySL);
      const lossH = Math.abs(ySL - yEntry);

      const emaLine = emaPoints.length > 1 ? `<polyline fill="none" stroke="#a855f7" stroke-width="1.2" points="${emaPoints.join(' ')}"/>` : "";

      return `
        <div class="chart-box">
          <svg viewBox="0 0 ${W} ${H}" width="100%" height="165">
            <rect x="6" y="${yRes - 4}" width="${chartRight - 6}" height="8" fill="#ef4444" opacity="0.18"/>
            <text x="10" y="${yRes + 2}" fill="#fca5a5" font-size="7" font-weight="bold">SUPPLY OB</text>

            <rect x="6" y="${ySup - 4}" width="${chartRight - 6}" height="8" fill="#22c55e" opacity="0.18"/>
            <text x="10" y="${ySup + 2}" fill="#86efac" font-size="7" font-weight="bold">DEMAND OB</text>

            <rect x="${rrX}" y="${profTop}" width="${rrW}" height="${profH}" fill="#22c55e" opacity="0.22"/>
            <rect x="${rrX}" y="${lossTop}" width="${rrW}" height="${lossH}" fill="#ef4444" opacity="0.22"/>

            ${candles.length > 0 ? candleSvg : ""}
            ${emaLine}
            ${trendlineSvg}
            ${sweepMarker}
            ${bosTag}

            <line x1="6" y1="${yLive}" x2="${chartRight}" y2="${yLive}" stroke="#facc15" stroke-width="1" stroke-dasharray="2,2"/>
            <text x="${chartRight + 3}" y="${yLive + 3}" fill="#facc15" font-size="7.5" font-weight="bold">LIVE</text>

            <line x1="6" y1="${yTgt}" x2="${chartRight}" y2="${yTgt}" stroke="#34d399" stroke-width="1.3" stroke-dasharray="4,2"/>
            <text x="${chartRight + 3}" y="${yTgt + 3}" fill="#34d399" font-size="8" font-weight="bold">TGT</text>

            <line x1="6" y1="${yEntry}" x2="${chartRight}" y2="${yEntry}" stroke="#38bdf8" stroke-width="1.5"/>
            <text x="${chartRight + 3}" y="${yEntry + 3}" fill="#38bdf8" font-size="8" font-weight="bold">ENT</text>

            <line x1="6" y1="${ySL}" x2="${chartRight}" y2="${ySL}" stroke="#f87171" stroke-width="1.3" stroke-dasharray="4,2"/>
            <text x="${chartRight + 3}" y="${ySL + 3}" fill="#f87171" font-size="8" font-weight="bold">SL</text>
          </svg>
          <div class="chart-legend">
            <span><span style="color:#facc15">--- Live Tick</span> | <span style="color:#06b6d4">--- Trend</span> | <span style="color:#a855f7">~ EMA21</span></span>
            <span style="color:#4ade80">● Live Candle Auto-Refresh</span>
          </div>
        </div>`;
    }

    async function pollMLServer(forceScan = false) {
      try {
        const endpoint = forceScan ? "/api/signals?force=true" : "/api/signals";
        const res = await fetch(BASE_URL + endpoint);
        const data = await res.json();

        if (data.videos_watched !== undefined) document.getElementById("vidWatched").innerText = data.videos_watched;
        if (data.historical_charts !== undefined) document.getElementById("chartsRead").innerText = data.historical_charts.toLocaleString();
        if (data.learned_total !== undefined) document.getElementById("stratCount").innerText = data.learned_total;

        document.getElementById("mlStatusMsg").innerText = data.status_msg || "⚡ Live Chart Auto-Refresh Active!";
        document.getElementById("status").innerText = `🟢 Live Chart Synced • ${data.updated_at}`;

        const list = document.getElementById("signalsList");
        if (!data.signals || data.signals.length === 0) {
          list.innerHTML = `<div class="card">🔄 25-Linked ML live market scan kar raha hai (2–3 second)...</div>`;
          return;
        }

        let htmlBuffer = "";
        data.signals.forEach((s, idx) => {
          const isLong = s.signal.includes("LONG");
          const tagsHtml = (s.strategies_used || []).map(t => `<span class="strat-tag">⚡ ${t}</span>`).join("");
          const chartHtml = renderMarkedChart(s);
          const markDetailsHtml = (s.marking_details || []).map(m => `<div>${m}</div>`).join("");
          const livePriceTag = s.live_price ? `<span class="live-pill">LIVE: $${s.live_price}</span>` : "";

          htmlBuffer += `
            <div class="card" id="card-${idx}">
              <div class="card-top">
                <div>
                  <span class="symbol">${s.symbol}</span>
                  ${livePriceTag}
                  <span style="font-size:12px;color:#fbbf24"> (ML: ${s.ml_prob}%)</span>
                </div>
                <span class="${isLong ? 'badge-long' : 'badge-short'}">${s.signal}</span>
              </div>

              <div class="tags-row">${tagsHtml}</div>

              <div id="chart-wrap-${idx}">${chartHtml}</div>

              ${markDetailsHtml ? `<div class="mark-details"><b>📌 ML Decision & Chart Marking:</b>${markDetailsHtml}</div>` : ''}

              ${s.profit_pct ? `
              <div class="profit-bar">
                <span>💰 ML Profit: +${s.profit_pct}% (₹${s.profit_10k} on ₹10k)</span>
                <span style="color:#f87171">SL Risk: -${s.risk_pct}%</span>
              </div>` : ''}

              <div class="time-bar">
                <span>🟢 <b>Entry:</b> ${s.entry_time || ''}</span>
                <span>🏁 <b>Exit Window:</b> ${s.exit_time || ''}</span>
              </div>

              <div class="tf-strip">📊 <b>5m–1Y (12-TF):</b> ${s.tf_summary || ''}</div>

              <div class="verdict">👑 <b>Master ML Decision & Soch:</b><br/>${s.ai_reasoning || ''}</div>

              <div class="grid">
                <div class="box">
                  <div class="label">ML ENTRY</div>
                  <div class="val" style="color:#38bdf8">$${s.entry}</div>
                  <div class="inr">₹${s.entry_inr || ''}</div>
                </div>
                <div class="box">
                  <div class="label">ML STOP LOSS</div>
                  <div class="val" style="color:#f87171">$${s.stop_loss}</div>
                  <div class="inr">₹${s.sl_inr || ''}</div>
                </div>
                <div class="box">
                  <div class="label">ML TARGET</div>
                  <div class="val" style="color:#34d399">$${s.target}</div>
                  <div class="inr">₹${s.tgt_inr || ''}</div>
                </div>
              </div>
            </div>`;
        });
        list.innerHTML = htmlBuffer;
      } catch (e) {}
    }

    async function startAutoLearn() {
      const url = urlInput.value.trim();
      const lStatus = document.getElementById("learnStatus");
      if (!url) return;

      localStorage.setItem("active_channel_link", url);
      lStatus.style.color = "#fbbf24";
      lStatus.innerText = "YouTube videos dhundh kar queue mein daal raha hai...";

      try {
        const res = await fetch(BASE_URL + "/api/start-channel-learning", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ channel_url: url })
        });
        const data = await res.json();
        if (data.error) {
          lStatus.style.color = "#f87171";
          lStatus.innerText = data.error;
        } else {
          lStatus.style.color = "#34d399";
          lStatus.innerText = "✅ " + data.message;
        }
      } catch (e) {
        lStatus.style.color = "#f87171";
        lStatus.innerText = "Server start ho raha hai, 20 sec baad try karein.";
      }
    }

    async function checkAutoStatus() {
      try {
        const res = await fetch(BASE_URL + "/api/auto-status");
        const st = await res.json();
        document.getElementById("vidWatched").innerText = st.videos_watched || 0;
        document.getElementById("chartsRead").innerText = (st.historical_charts || 0).toLocaleString();
        document.getElementById("stratCount").innerText = st.learned_count || 0;

        const lStatus = document.getElementById("learnStatus");
        if (st.running || st.remaining_videos > 0) {
          lStatus.style.color = "#38bdf8";
          lStatus.innerText = `🔄 24/7 YouTube Auto-Learner Active... Bachi videos: ${st.remaining_videos}`;
        } else {
          localStorage.removeItem("active_channel_link");
          lStatus.style.color = "#34d399";
          lStatus.innerText = `✅ 24/7 YouTube Auto-Learner Active — Nayi videos khud dhundh raha hai.`;
        }
      } catch (e) {}
    }

    pollMLServer(false);
    checkAutoStatus();
    // Auto-refresh live chart candles & live price every 2 seconds!
    setInterval(() => pollMLServer(false), 2000);
    setInterval(checkAutoStatus, 10000);
  </script>
</body>
</html>
