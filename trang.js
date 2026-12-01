"use strict";
const get = (id) => document.getElementById(id);
const number = (value, places = 2) => value.toLocaleString("vi-VN", {
  minimumFractionDigits: places, maximumFractionDigits: places,
});
const signed = (value) => (value > 0 ? "+" : "−") + number(Math.abs(value), 3);

function metric(label, value, tag = "strong") {
  const el = document.createElement("div");
  const name = document.createElement("span");
  const result = document.createElement(tag);
  name.textContent = label;
  result.textContent = value;
  el.append(name, result);
  return el;
}

function showDigits() {
  const rho = get("rho").value;
  const d = duLieu.digits[rho];
  const rows = d.counts.map((n, i) => {
    const row = document.createElement("div");
    row.className = "bar-row";
    const rank = document.createElement("span");
    rank.textContent = "Hạng " + (i + 1);
    const track = document.createElement("div");
    track.className = "track";
    const fill = document.createElement("div");
    fill.className = "fill";
    fill.style.width = (100 * n / 110) + "%";
    track.append(fill);
    const count = document.createElement("b");
    count.textContent = n;
    row.append(rank, track, count);
    return row;
  });
  const key = document.createElement("p");
  key.className = "bar-key";
  key.textContent = "Vạch đứt màu cam biểu thị hạn ngạch 40 ảnh mỗi cụm.";
  get("bars").replaceChildren(...rows, key);
  get("digit-metrics").replaceChildren(metric("Gán tự do", number(d.free, 3) + "%"),
    metric("Hạn ngạch đều", number(d.quota, 3) + "%"), metric("Trần do hạn ngạch", number(d.ceiling) + "%"));
  const [diff, low, high] = d.interval;
  get("rq1-note").textContent = "Ở ρ = " + rho + ", hạn ngạch đều làm " +
    (diff > 0 ? "tăng " : "giảm ") + number(Math.abs(diff), 3) +
    " điểm phần trăm so với gán tự do. Hiệu số ghép cặp là " + signed(diff) +
    " điểm, với khoảng 95% từ " + number(low) + " đến " + number(high) + " điểm trên mười lần chia.";
}

function showCifar() {
  const d = duLieu.cifar[get("version").value + "_" + get("seed").value + "_" + get("method").value];
  const head = document.createElement("thead");
  const tr = head.insertRow();
  ["Lớp", ...Array.from({length: 10}, (_, i) => i)].forEach((v, i) => {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = v;
    if (i === 6) th.className = "split-col";
    tr.append(th);
  });
  const body = document.createElement("tbody");
  d.matrix.forEach((row, truth) => {
    const line = body.insertRow();
    if (truth === 5) line.className = "split-row";
    const name = document.createElement("th");
    name.scope = "row";
    name.textContent = truth;
    line.append(name);
    row.forEach((count, predicted) => {
      const cell = line.insertCell();
      cell.textContent = count;
      cell.title = "Lớp thật " + truth + ", lớp được gán " + predicted + ": " + count + " ảnh";
      if (predicted === 5) cell.className = "split-col";
      const t = count / 20;
      cell.style.backgroundColor = "rgb(" + [239 - 213*t, 246 - 151*t, 240 - 165*t].map(Math.round).join(",") + ")";
      cell.style.color = t > .55 ? "#fff" : "#243e34";
    });
  });
  get("heat").replaceChildren(head, body);
  get("cifar-metrics").replaceChildren(metric("Chính xác chung", number(d.all, 1) + "%", "b"),
    metric("Chính xác lớp mới", number(d.new, 0) + "%", "b"),
    metric("Ảnh mới ghép vào lớp cũ", number(d.misdirected, 0) + " / 100", "b"),
    metric("Cụm có ảnh", d.occupied + " / 10", "b"));
}
get("rho").addEventListener("change", showDigits);
get("version").addEventListener("change", showCifar);
get("method").addEventListener("change", showCifar);
get("seed").addEventListener("change", showCifar);
showDigits();
showCifar();
