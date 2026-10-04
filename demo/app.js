/* Pelak — browser port of the classical pipeline (Python → OpenCV.js).
 *
 * Same stages, same constants, same order as the Python package:
 *   detect → rectify → quality → OCR (template/chamfer) → normalise
 *   → parse (grammar + provinces) → confidence
 *
 * Everything runs client-side; nothing is uploaded anywhere.
 */

"use strict";

/* ----------------------------------------------------------------------
 * Domain data (mirrors pelak/parsing/data/*.yaml)
 * -------------------------------------------------------------------- */

const PRIVATE_LETTERS = ["ب", "ج", "د", "س", "ص", "ط", "ق", "ل", "م", "ن", "و", "ه", "ی"];

const LETTER_CATEGORIES = {
  "ا": "government", "پ": "police", "ت": "taxi", "ث": "military",
  "ز": "military", "ژ": "disabled", "ش": "military", "ع": "public",
  "ف": "military", "ک": "agricultural", "گ": "temporary",
  "D": "diplomatic", "S": "diplomatic",
};
for (const ch of PRIVATE_LETTERS) if (!LETTER_CATEGORIES[ch]) LETTER_CATEGORIES[ch] = "private";

const PLATE_TYPE_FA = {
  private: "شخصی", taxi: "تاکسی", government: "دولتی",
  police: "نیروی انتظامی", military: "نیروی مسلح", public: "عمومی",
  temporary: "گذرموقت", agricultural: "کشاورزی", disabled: "جانبازان",
  diplomatic: "دیپلماتیک", unknown: "نامشخص",
};

const CODE_TO_PROVINCES = {};
{
  const provinces = {
    "آذربایجان شرقی": [15, 25, 35], "آذربایجان غربی": [17, 27, 37],
    "اردبیل": [91], "اصفهان": [13, 23, 43, 53, 67],
    "البرز": [21, 30, 38, 68, 78], "ایلام": [98], "بوشهر": [48, 58],
    "تهران": [11, 21, 22, 33, 38, 44, 55, 66, 77, 78, 88, 99, 10, 20, 30, 40, 50, 60, 70],
    "چهارمحال و بختیاری": [71, 81], "خراسان جنوبی": [32, 42, 52],
    "خراسان رضوی": [12, 32, 42, 36, 74], "خراسان شمالی": [26, 32, 42],
    "خوزستان": [14, 24, 34], "زنجان": [87, 97], "سمنان": [86, 96],
    "سیستان و بلوچستان": [85, 95], "فارس": [63, 73, 83, 93],
    "قزوین": [79, 89], "قم": [16], "کردستان": [51, 61],
    "کرمان": [45, 65, 75], "کرمانشاه": [19, 29], "کهگیلویه و بویراحمد": [49],
    "گلستان": [59, 69], "گیلان": [46, 56, 76], "لرستان": [31, 41],
    "مازندران": [62, 72, 82, 92], "مرکزی": [47, 57], "هرمزگان": [84, 94],
    "همدان": [18, 28], "یزد": [54, 64],
  };
  for (const [name, codes] of Object.entries(provinces))
    for (const c of codes) (CODE_TO_PROVINCES[c] ||= []).push(name);
}

/* ----------------------------------------------------------------------
 * Persian normalisation (mirrors pelak/normalization.py)
 * -------------------------------------------------------------------- */

const PERSIAN_DIGITS = "۰۱۲۳۴۵۶۷۸۹";
const ASCII_DIGITS = "0123456789";

const DIGIT_TABLE = {};
for (let i = 0; i < 10; i++) {
  DIGIT_TABLE[PERSIAN_DIGITS[i].codePointAt(0)] = ASCII_DIGITS[i];
  DIGIT_TABLE["٠١٢٣٤٥٦٧٨٩"[i].codePointAt(0)] = ASCII_DIGITS[i];
  DIGIT_TABLE["０１２３４５６７８９"[i].codePointAt(0)] = ASCII_DIGITS[i];
}

const LETTER_ALIASES = {
  "ي": "ی", "ك": "ک", "إ": "ا", "أ": "ا", "آ": "ا",
  "ة": "ه", "ۀ": "ه", "ه‌": "ه", "ﺑ": "ب", "ﺒ": "ب",
  "ﯼ": "ی", "ﯽ": "ی", "ى": "ی",
};

const NOISE_RE = /[|\[\]{}()<>«»„“”"'`~^°·•,;:_\-–—=+*#%&$@!?/\\\t\n\r ]/g;
const CONTROL_RE = /[\u200b-\u200f\u202a-\u202e\u2066-\u2069\u064b-\u065f\u0670]/g;

function normalizePlateText(raw) {
  if (!raw) return "";
  let text = String(raw).normalize("NFKC");
  text = text.replace(CONTROL_RE, "").replace(/\u0640/g, "");
  text = [...text].map((ch) => LETTER_ALIASES[ch] ?? ch).join("");
  text = text.replace(NOISE_RE, "");
  return [...text].map((ch) => DIGIT_TABLE[ch.codePointAt(0)] ?? ch).join("");
}

function toPersianDisplay(asciiText) {
  return [...String(asciiText)].map((ch) => {
    const i = ASCII_DIGITS.indexOf(ch);
    return i >= 0 ? PERSIAN_DIGITS[i] : ch;
  }).join("");
}

/* ----------------------------------------------------------------------
 * Plate parser (mirrors pelak/parsing/iranian_plate.py)
 * -------------------------------------------------------------------- */

const MAIN_PATTERN = /^(\d{2})(\D{1})(\d{3})$/;
const DIGITS_ONLY = /^\d+$/;

function parsePlate(mainChars, provinceChars) {
  // characters: [{char, zone, xCenter}] — zones already split by the OCR
  const main = normalizePlateText(mainChars);
  const province = normalizePlateText(provinceChars);

  const out = {
    twoDigit: "", letter: "", threeDigit: "", provinceCode: "",
    provinceNames: [], plateType: "unknown", validation: "invalid",
    parserConfidence: 0, issues: [],
  };

  const m = main.match(MAIN_PATTERN);
  if (!m) {
    out.issues.push(`unparsable plate body: ${main || "(empty)"}`);
    return grade(out);
  }
  out.twoDigit = m[1];
  out.letter = LETTER_ALIASES[m[2]] ?? m[2];
  out.threeDigit = m[3];

  if (province) {
    if (DIGITS_ONLY.test(province) && province.length === 2) {
      out.provinceCode = province;
      out.provinceNames = CODE_TO_PROVINCES[parseInt(province, 10)] || [];
      if (!out.provinceNames.length) out.issues.push(`unknown province code: ${province}`);
    } else {
      out.issues.push(`invalid province code: ${province}`);
    }
  } else {
    out.issues.push("province code missing");
  }

  // category from the middle letter (authoritative)
  out.plateType = LETTER_CATEGORIES[out.letter] ?? "unknown";
  return grade(out);
}

function grade(out) {
  const issues = [...out.issues];
  if (!out.twoDigit) issues.push("missing 2-digit group");
  if (!out.letter) issues.push("missing middle letter");
  else if (!LETTER_CATEGORIES[out.letter]) issues.push(`letter not used on Iranian plates: ${out.letter}`);
  if (!out.threeDigit) issues.push("missing 3-digit group");
  if (!out.provinceCode) issues.push("missing province code");
  else if (out.provinceCode.length === 2 && DIGITS_ONLY.test(out.provinceCode)) {
    const n = parseInt(out.provinceCode, 10);
    if (n < 10 || n > 99) issues.push(`province code out of range: ${out.provinceCode}`);
  }

  const hardFail = issues.some((s) =>
    s.includes("unparsable") || s.includes("not used on Iranian plates") || s.includes("invalid province"));
  if (hardFail || !(out.twoDigit || out.threeDigit)) out.validation = "invalid";
  else if (issues.length) out.validation = "uncertain";
  else out.validation = "valid";

  // structural completeness (same weights as Python)
  let score = 0;
  if (out.twoDigit) score += 0.25;
  if (out.letter) score += 0.25;
  if (out.threeDigit) score += 0.30;
  if (out.provinceCode) score += 0.20;
  if (out.validation === "invalid") score = Math.min(score * 0.5, 0.5);
  out.parserConfidence = Math.round(Math.min(score, 1) * 10000) / 10000;
  out.issues = issues;
  return out;
}

/* ----------------------------------------------------------------------
 * Glyph templates (mirrors pelak/ocr/templates.py — canvas instead of PIL)
 * -------------------------------------------------------------------- */

const CANVAS_W = 48, CANVAS_H = 64;
const INNER_W = 38, INNER_H = 54;

const RECOGNITION_ALPHABET = [...PERSIAN_DIGITS, ...Object.keys(LETTER_CATEGORIES)];

const templateBank = { full: {}, digits: {}, letters: {}, zero: {} };

async function buildTemplateBanks() {
  const faces = [
    await new FontFace("Vazirmatn", "url(assets/fonts/Vazirmatn-Regular.ttf)").load(),
    await new FontFace("Vazirmatn", "url(assets/fonts/Vazirmatn-Bold.ttf)", { weight: "700" }).load(),
  ];
  for (const f of faces) document.fonts.add(f);

  const measure = document.createElement("canvas").getContext("2d");
  const render = (ch, bold) => {
    const weight = bold ? "700 " : "";
    // pass 1 — measure at size 56 (same as the Python engine)
    measure.font = `${weight}56px Vazirmatn`;
    const m1 = measure.measureText(ch);
    const gw = m1.width;
    const gh = m1.actualBoundingBoxAscent + m1.actualBoundingBoxDescent;
    if (gw <= 0 || gh <= 0) return null;

    // pass 2 — re-render scaled to fill the inner box (never a clipped draw)
    const scale = Math.min(INNER_W / gw, INNER_H / gh);
    const size = Math.max(6, Math.round(56 * scale));
    measure.font = `${weight}${size}px Vazirmatn`;
    const m2 = measure.measureText(ch);
    const sw = m2.actualBoundingBoxLeft + m2.actualBoundingBoxRight;
    const sh = m2.actualBoundingBoxAscent + m2.actualBoundingBoxDescent;
    const x = (CANVAS_W - sw) / 2 + m2.actualBoundingBoxLeft;
    const y = (CANVAS_H - sh) / 2 + m2.actualBoundingBoxAscent;

    const cnv = document.createElement("canvas");
    cnv.width = CANVAS_W; cnv.height = CANVAS_H;
    const ctx = cnv.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);
    ctx.font = `${weight}${size}px Vazirmatn`;
    ctx.fillStyle = "#000";
    ctx.fillText(ch, x, y);

    // binarise: glyph (dark) → 255 white-on-black, like the Python bank
    const data = ctx.getImageData(0, 0, CANVAS_W, CANVAS_H).data;
    const gray = new Uint8Array(CANVAS_W * CANVAS_H);
    for (let i = 0; i < gray.length; i++)
      gray[i] = data[i * 4] < 128 ? 255 : 0;
    return cv.matFromArray(CANVAS_H, CANVAS_W, cv.CV_8UC1, gray);
  };

  for (const ch of RECOGNITION_ALPHABET) {
    const regular = render(ch, false), bold = render(ch, true);
    templateBank.full[ch] = [regular, bold].filter(Boolean);
    if (PERSIAN_DIGITS.includes(ch)) templateBank.digits[ch] = templateBank.full[ch];
    else templateBank.letters[ch] = templateBank.full[ch];
  }
  templateBank.zero["۰"] = templateBank.full["۰"];
}

/* ----------------------------------------------------------------------
 * Chamfer matching (mirrors pelak/ocr/templates.py match_glyph)
 * -------------------------------------------------------------------- */

const _whiteCanvas = () => {
  const m = new cv.Mat(CANVAS_H, CANVAS_W, cv.CV_8UC1, new cv.Scalar(255));
  return m;
};

function distanceField(binaryMat) {
  // distance to the nearest glyph pixel: invert first (glyph → zero)
  const inv = new cv.Mat();
  cv.subtract(_whiteCanvas(), binaryMat, inv);
  const dt8 = new cv.Mat();
  cv.distanceTransform(inv, dt8, cv.DIST_L2, 3);
  const dt32 = new cv.Mat();
  dt8.convertTo(dt32, cv.CV_32F);
  inv.delete(); dt8.delete();
  return dt32;
}

const _dtCache = new Map();
function templateDT(tmpl) {
  let dt = _dtCache.get(tmpl);
  if (!dt) {
    dt = distanceField(tmpl);
    _dtCache.set(tmpl, dt);
  }
  return dt;
}

function matchGlyph(patchMat, bank) {
  const patchDT = distanceField(patchMat);
  let bestChar = "?", bestScore = -1;
  const res = new cv.Mat();

  for (const [ch, templates] of Object.entries(bank)) {
    for (const tmpl of templates) {
      cv.matchTemplate(patchDT, templateDT(tmpl), res, cv.TM_CCOEFF_NORMED);
      const score = cv.minMaxLoc(res).maxVal;
      if (score > bestScore) { bestScore = score; bestChar = ch; }
    }
  }
  res.delete(); patchDT.delete();
  if (Number.isNaN(bestScore)) return { char: "?", score: 0 };
  return { char: bestChar, score: Math.min(Math.max(bestScore, 0), 1) };
}

/* normalise a glyph patch onto the template canvas, aspect preserved */
function normalisePatch(patch) {
  // patch: binary ROI Mat (glyph = 255)
  const canvas = new cv.Mat(CANVAS_H, CANVAS_W, cv.CV_8UC1, new cv.Scalar(0));
  const ph = patch.rows, pw = patch.cols;
  if (ph === 0 || pw === 0) return canvas;
  const scale = Math.min(CANVAS_W / pw, CANVAS_H / ph);
  const nw = Math.max(1, Math.round(pw * scale));
  const nh = Math.max(1, Math.round(ph * scale));
  const resized = new cv.Mat();
  cv.resize(patch, resized, new cv.Size(nw, nh), 0, 0, cv.INTER_LINEAR);
  const roi = canvas.roi(new cv.Rect((CANVAS_W - nw) >> 1, (CANVAS_H - nh) >> 1, nw, nh));
  resized.copyTo(roi);
  roi.delete(); resized.delete();
  return canvas;
}

/* ----------------------------------------------------------------------
 * Template OCR engine (mirrors pelak/ocr/template_engine.py)
 * -------------------------------------------------------------------- */

const OCR = {
  STRIP_CUT: 0.06,
  MAIN_ZONE_END: 0.75,
  BOUNDARY_INK_MAX: 0.06,
  BOUNDARY_MIN_WIDTH: 0.03,
  VALLEY_INK_RATIO: 0.18,
  SPLIT_ASPECT: 0.90,
  MIN_HEIGHT_RATIO: 0.20,
  MAX_HEIGHT_RATIO: 0.98,
  MIN_ASPECT: 0.12,
  MAX_ASPECT: 1.10,
  CONTAINER_RATIO: 0.70,
  DOT_MIN_RATIO: 0.04,
  DOT_MAX_RATIO: 0.34,
  DOT_MIN_FILL: 0.55,
  FLOOR: 0.35,
};

function removeFrameLines(binary) {
  // subtract long thin lines (province box border) so they can't merge glyphs
  const h = binary.rows, w = binary.cols;
  const hk = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(Math.max(8, Math.round(w * 0.15)), 1));
  const vk = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(1, Math.max(8, Math.round(h * 0.70))));
  const hLines = new cv.Mat(), vLines = new cv.Mat(), lines = new cv.Mat(), out = new cv.Mat();
  cv.morphologyEx(binary, hLines, cv.MORPH_OPEN, hk);
  cv.morphologyEx(binary, vLines, cv.MORPH_OPEN, vk);
  cv.bitwise_or(hLines, vLines, lines);
  cv.subtract(binary, lines, out);
  hk.delete(); vk.delete(); hLines.delete(); vLines.delete(); lines.delete();
  return out;
}

function columnInk(mat) {
  // ink per column: count of nonzero pixels
  const h = mat.rows, w = mat.cols, d = mat.data;
  const ink = new Array(w).fill(0);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) if (d[row + x]) ink[x]++;
  }
  return ink;
}

function splitByProjection(patch, bx, by) {
  const ink = columnInk(patch);
  const maxInk = Math.max(1, ...ink);
  const threshold = OCR.VALLEY_INK_RATIO * maxInk;
  const runs = [];
  let start = null;
  for (let i = 0; i < ink.length; i++) {
    if (ink[i] > threshold && start === null) start = i;
    else if (ink[i] <= threshold && start !== null) { runs.push([start, i - start]); start = null; }
  }
  if (start !== null) runs.push([start, ink.length - start]);
  if (runs.length <= 1) return [[bx, by, patch.cols, patch.rows]];

  const boxes = [];
  for (const [rx, rw] of runs) {
    if (rw < 2) continue;
    let y0 = -1, y1 = -1;
    for (let y = 0; y < patch.rows; y++) {
      let any = false;
      for (let x = rx; x < rx + rw; x++) if (patch.data[y * patch.cols + x]) { any = true; break; }
      if (any) { if (y0 === -1) y0 = y; y1 = y; }
    }
    if (y0 === -1) continue;
    boxes.push([bx + rx, by + y0, rw, y1 - y0 + 1]);
  }
  return boxes.length ? boxes : [[bx, by, patch.cols, patch.rows]];
}

function glyphPlausible(b, height) {
  const [x, y, bw, bh] = b;
  if (bh < OCR.MIN_HEIGHT_RATIO * height || bh > OCR.MAX_HEIGHT_RATIO * height) return false;
  if (bw < 2 || bh < 2) return false;
  return !(bw < OCR.MIN_ASPECT * bh || bw > OCR.MAX_ASPECT * bh);
}

function containsBox(outer, inner) {
  return outer[0] <= inner[0] && outer[1] <= inner[1] &&
    outer[0] + outer[2] >= inner[0] + inner[2] && outer[1] + outer[3] >= inner[1] + inner[3];
}

function looksLikeZeroDot(contour, bw, bh, height) {
  if (bh < OCR.DOT_MIN_RATIO * height || bh > OCR.DOT_MAX_RATIO * height) return false;
  const ar = bw / Math.max(1, bh);
  if (ar < 0.55 || ar > 1.9) return false;
  return cv.contourArea(contour) / (bw * bh) >= OCR.DOT_MIN_FILL;
}

function ocrSegment(binary) {
  const height = binary.rows, width = binary.cols;
  const contours = new cv.MatVector();
  const hierarchy = new cv.Mat();
  cv.findContours(binary, contours, hierarchy, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE);
  if (contours.size() === 0) { contours.delete(); hierarchy.delete(); return []; }

  const bboxes = [];
  const dots = [];
  for (let i = 0; i < contours.size(); i++) {
    const c = contours.get(i);
    const { x, y, width: bw, height: bh } = cv.boundingRect(c);
    if (bw < 2 || bh < 2) { c.delete(); continue; }
    if (x / width < OCR.STRIP_CUT) { c.delete(); continue; }       // blue strip content
    if (bh > OCR.MAX_HEIGHT_RATIO * height) { c.delete(); continue; }

    const parent = hierarchy.data32S[i * 4 + 3];
    if (parent !== -1) {
      const p = contours.get(parent);
      const pb = cv.boundingRect(p);
      if (pb.height <= OCR.CONTAINER_RATIO * height && containsBox(
        [pb.x, pb.y, pb.width, pb.height], [x, y, bw, bh])) { c.delete(); p.delete(); continue; }
      p.delete();
    }
    if (bh < OCR.MIN_HEIGHT_RATIO * height) {
      if (looksLikeZeroDot(c, bw, bh, height)) dots.push([x, y, bw, bh]);
      c.delete();
      continue;
    }
    bboxes.push([x, y, bw, bh]);
    c.delete();
  }

  // split merged blobs at low-ink valleys
  let split = [];
  for (const [bx, by, bw, bh] of bboxes) {
    const patch = binary.roi(new cv.Rect(bx, by, bw, bh));
    if (bw <= OCR.SPLIT_ASPECT * bh) split.push([bx, by, bw, bh]);
    else split.push(...splitByProjection(patch, bx, by));
    patch.delete();
  }
  split = split.filter((b) => glyphPlausible(b, height));

  // merge boxes that overlap horizontally (Persian ۱ flag disconnecting)
  split.sort((a, b) => a[0] - b[0]);
  const merged = [];
  for (const box of split) {
    if (!merged.length) { merged.push(box); continue; }
    const last = merged[merged.length - 1];
    const overlap = Math.min(last[0] + last[2], box[0] + box[2]) - Math.max(last[0], box[0]);
    if (overlap > 0.6 * Math.min(last[2], box[2])) {
      merged[merged.length - 1] = [
        Math.min(last[0], box[0]), Math.min(last[1], box[1]),
        Math.max(last[0] + last[2], box[0] + box[2]) - Math.min(last[0], box[0]),
        Math.max(last[1] + last[3], box[1] + box[3]) - Math.min(last[1], box[1]),
      ];
    } else merged.push(box);
  }

  // main/province boundary: longest low-ink column band in the right 38%
  const ink = columnInk(binary);
  const low = ink.map((v) => v < OCR.BOUNDARY_INK_MAX * height);
  let bestLen = 0, bestX = null, runStart = null;
  for (let x = Math.floor(width * 0.62); x < width; x++) {
    if (low[x]) { if (runStart === null) runStart = x; }
    else if (runStart !== null) {
      if (x - runStart > bestLen) { bestLen = x - runStart; bestX = runStart; }
      runStart = null;
    }
  }
  if (runStart !== null && width - runStart > bestLen) { bestLen = width - runStart; bestX = runStart; }
  const boundary = (bestX !== null && bestLen >= OCR.BOUNDARY_MIN_WIDTH * width) ? bestX : width * OCR.MAIN_ZONE_END;

  let glyphs = merged.map((b) => ({
    x: b[0], y: b[1], w: b[2], h: b[3],
    zone: b[0] + b[2] / 2 >= boundary ? "province" : "main",
  }));
  for (const b of dots)
    glyphs.push({ x: b[0], y: b[1], w: b[2], h: b[3], zone: b[0] + b[2] / 2 >= boundary ? "province" : "main" });

  // province box shows "ایران" above the digits — keep the 2 bottom-most
  const prov = glyphs.filter((g) => g.zone === "province");
  if (prov.length > 2) {
    prov.sort((a, b) => (a.y + a.h) - (b.y + b.h));
    const keep = new Set(prov.slice(-2));
    glyphs = glyphs.filter((g) => g.zone !== "province" || keep.has(g));
  }

  glyphs.sort((a, b) => a.x - b.x);
  contours.delete(); hierarchy.delete();
  return glyphs;
}

function ocrRead(grayCrop) {
  // Otsu binarisation (glyph pixels white), then close small glyph gaps
  const otsu = new cv.Mat();
  cv.threshold(grayCrop, otsu, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU);
  const binary = new cv.Mat();
  const k3 = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3, 3));
  cv.morphologyEx(otsu, binary, cv.MORPH_CLOSE, k3);
  otsu.delete(); k3.delete();
  const clean = removeFrameLines(binary);
  binary.delete();

  const glyphs = ocrSegment(clean);
  const height = clean.rows, width = clean.cols;
  const tallest = glyphs.length ? Math.max(...glyphs.map((g) => g.h)) : height;

  const characters = [];
  let dropped = 0;
  for (const g of glyphs) {
    const roi = clean.roi(new cv.Rect(g.x, g.y, g.w, g.h));
    const patch = normalisePatch(roi);
    roi.delete();

    const isDot = g.h <= 0.45 * tallest;
    const bank = isDot ? templateBank.zero : (g.zone === "province" ? templateBank.digits : templateBank.full);
    const { char, score } = matchGlyph(patch, bank);
    patch.delete();
    if (isDot && score < Math.max(OCR.FLOOR, 0.55)) { dropped++; continue; }
    if (score < OCR.FLOOR) { dropped++; continue; }
    characters.push({ char, score, zone: g.zone, xCenter: (g.x + g.w / 2) / width });
  }

  // grammar-constrained second pass for 6-glyph main bodies
  const main = characters.filter((c) => c.zone === "main");
  if (main.length === 6) {
    const digits = new Set([...PERSIAN_DIGITS]);
    for (let slot = 0; slot < 6; slot++) {
      const ch = main[slot];
      const g = glyphs.find((gg) => gg.zone === "main" && Math.abs(((gg.x + gg.w / 2) / width) - ch.xCenter) < 1e-6);
      if (!g) continue;
      const roi = clean.roi(new cv.Rect(g.x, g.y, g.w, g.h));
      const patch = normalisePatch(roi);
      roi.delete();
      const full = matchGlyph(patch, templateBank.full);
      const wantLetter = slot === 2;
      const isLetter = !digits.has(full.char);
      if (wantLetter === isLetter) { patch.delete(); continue; }
      const alt = matchGlyph(patch, wantLetter ? templateBank.letters : templateBank.digits);
      patch.delete();
      if (alt.score >= full.score * 0.80) {
        const idx = characters.indexOf(ch);
        if (idx >= 0) characters[idx] = { ...ch, char: alt.char, score: alt.score };
      }
    }
  }

  characters.sort((a, b) => (a.zone === b.zone ? a.xCenter - b.xCenter : a.zone === "main" ? -1 : 1));
  clean.delete();

  const confidence = characters.length
    ? characters.reduce((s, c) => s + c.score, 0) / characters.length : 0;
  return { characters, confidence };
}

/* ----------------------------------------------------------------------
 * Classical detector (mirrors pelak/detection/classical.py)
 * -------------------------------------------------------------------- */

const DET = {
  MAX_SIDE: 1280,
  MIN_AREA: 600,
  LEFT_MARGIN: 0.13,
  RIGHT_MARGIN: 0.05,
  CONF_THRESHOLD: 0.30,
  IOU_THRESHOLD: 0.45,
  MAX_DETECTIONS: 16,
  MIN_PLATE_HEIGHT: 18,
  ASPECT_RANGE: [2.2, 6.5],
  PLATE_ASPECT: 4.7,
};

function rotatedRectPoints(center, size, angleDeg) {
  // the exact OpenCV RotatedRect::points algorithm
  const a = Math.sin(angleDeg * Math.PI / 180) * 0.5;
  const b = Math.cos(angleDeg * Math.PI / 180) * 0.5;
  const cx = center.x, cy = center.y, w = size.width, h = size.height;
  const p0 = { x: cx - a * h - b * w, y: cy + b * h - a * w };
  const p1 = { x: cx + a * h - b * w, y: cy - b * h - a * w };
  return [p0, p1, { x: 2 * cx - p0.x, y: 2 * cy - p0.y }, { x: 2 * cx - p1.x, y: 2 * cy - p1.y }];
}

function orderCorners(pts) {
  const s = pts.map((p) => p.x + p.y);
  const d = pts.map((p) => p.y - p.x);
  return [
    pts[s.indexOf(Math.min(...s))],   // top-left: min x+y
    pts[d.indexOf(Math.min(...d))],   // top-right: min y-x
    pts[s.indexOf(Math.max(...s))],   // bottom-right: max x+y
    pts[d.indexOf(Math.max(...d))],   // bottom-left: max y-x
  ];
}

function gradientMagnitude(gray) {
  const gx = new cv.Mat(), gy = new cv.Mat();
  const ax = new cv.Mat(), ay = new cv.Mat();
  cv.Sobel(gray, gx, cv.CV_16S, 1, 0, 3);
  cv.Sobel(gray, gy, cv.CV_16S, 0, 1, 3);
  cv.convertScaleAbs(gx, ax);
  cv.convertScaleAbs(gy, ay);
  const out = new cv.Mat();
  cv.addWeighted(ax, 0.5, ay, 0.5, 0, out);
  gx.delete(); gy.delete(); ax.delete(); ay.delete();
  return out;
}

function plateColourMask(bgr) {
  // white and yellow plate backgrounds, same thresholds as the Python engine
  const hsv = new cv.Mat();
  cv.cvtColor(bgr, hsv, cv.COLOR_BGR2HSV);
  const h = hsv.rows, w = hsv.cols, d = hsv.data;
  const mask = new cv.Mat(h, w, cv.CV_8UC1, new cv.Scalar(0));
  const md = mask.data;
  for (let i = 0, n = h * w; i < n; i++) {
    const hue = d[i * 3], sat = d[i * 3 + 1], val = d[i * 3 + 2];
    const white = sat < 60 && val > 170;
    const yellow = hue >= 18 && hue <= 38 && sat > 90 && val > 140;
    md[i] = white || yellow ? 255 : 0;
  }
  hsv.delete();
  return mask;
}

function boxesFromMask(mask) {
  const contours = new cv.MatVector();
  const hierarchy = new cv.Mat();
  cv.findContours(mask, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
  const boxes = [];
  for (let i = 0; i < contours.size(); i++) {
    const { x, y, width: w, height: h } = cv.boundingRect(contours.get(i));
    if (w * h >= DET.MIN_AREA && w >= 8 && h >= 6) boxes.push([x, y, w, h]);
  }
  contours.delete(); hierarchy.delete();
  return boxes;
}

function matStd(mat) {
  let sum = 0, sumSq = 0;
  const n = mat.rows * mat.cols, d = mat.data;
  for (let i = 0; i < n; i++) { sum += d[i]; sumSq += d[i] * d[i]; }
  const mean = sum / n;
  return Math.sqrt(Math.max(0, sumSq / n - mean * mean));
}

function iouBoxes(a, b) {
  const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = (a.x2 - a.x1) * (a.y2 - a.y1), areaB = (b.x2 - b.x1) * (b.y2 - b.y1);
  return inter / Math.max(1e-9, areaA + areaB - inter);
}

function detectPlates(image) {
  const h = image.rows, w = image.cols;
  let scale = 1, working = image;
  if (Math.max(h, w) > DET.MAX_SIDE) {
    scale = DET.MAX_SIDE / Math.max(h, w);
    working = new cv.Mat();
    cv.resize(image, working,
      new cv.Size(Math.max(1, Math.round(w * scale)), Math.max(1, Math.round(h * scale))),
      0, 0, cv.INTER_AREA);
  }

  const gray = new cv.Mat();
  cv.cvtColor(working, gray, cv.COLOR_BGR2GRAY);
  const edgeMap = gradientMagnitude(gray);
  const plateMask = plateColourMask(working);

  // candidate paths: edge blobs + bright/uniform regions
  const strong = new cv.Mat();
  cv.threshold(edgeMap, strong, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU);
  const closed = new cv.Mat();
  const kClose = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(19, 5));
  cv.morphologyEx(strong, closed, cv.MORPH_CLOSE, kClose);
  const opened = new cv.Mat();
  // vertical 2x1 open: drops single-row noise, keeps thin plate blobs
  const kOpen = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(1, 2));
  cv.morphologyEx(closed, opened, cv.MORPH_OPEN, kOpen);
  const candidates = boxesFromMask(opened);

  const colorOpened = new cv.Mat();
  const k5 = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(5, 5));
  cv.morphologyEx(plateMask, colorOpened, cv.MORPH_OPEN, k5);
  candidates.push(...boxesFromMask(colorOpened));

  strong.delete(); closed.delete(); opened.delete(); kClose.delete(); kOpen.delete(); colorOpened.delete(); k5.delete();

  // geometry filter + scoring
  const minH = DET.MIN_PLATE_HEIGHT * scale;
  let detections = [];
  for (const [x, y, bw, bh] of candidates) {
    if (bh < Math.max(8, minH * 0.8)) continue;
    const aspect = bw / bh;
    if (aspect < DET.ASPECT_RANGE[0] || aspect > DET.ASPECT_RANGE[1]) continue;

    const det = scoreCandidate(gray, edgeMap, plateMask, [x, y, bw, bh]);
    if (det) detections.push(det);
  }

  // greedy NMS
  detections.sort((a, b) => b.confidence - a.confidence);
  const kept = [];
  for (const cand of detections)
    if (kept.every((k) => iouBoxes(cand.bbox, k.bbox) < DET.IOU_THRESHOLD)) kept.push(cand);

 // tighten onto the plate body, then widen for strip/border
  const snugged = kept.map((d) => snugBox(d, plateMask));
  const expanded = snugged.map((d) => expandForPlate(d, gray, edgeMap, working.cols));
  expanded.sort((a, b) => b.confidence - a.confidence);

  let result = expanded.slice(0, DET.MAX_DETECTIONS);
  if (scale !== 1.0)
    result = result.map((d) => ({
      ...d,
      bbox: { x1: d.bbox.x1 / scale, y1: d.bbox.y1 / scale, x2: d.bbox.x2 / scale, y2: d.bbox.y2 / scale },
      quad: d.quad ? d.quad.map((p) => ({ x: p.x / scale, y: p.y / scale })) : null,
    }));

  gray.delete(); edgeMap.delete(); plateMask.delete();
  if (working !== image) working.delete();
  return result;
}

function scoreCandidate(gray, edgeMap, plateMask, box) {
  const [x, y, w, h] = box;
  const x1 = x, y1 = y, x2 = x + w, y2 = y + h;
  const crop = gray.roi(new cv.Rect(x, y, w, h));
  const size = w * h;

  // 1. edge density
  const edges = new cv.Mat();
  cv.Canny(crop, edges, 60, 160);
  const edgeDensity = cv.countNonZero(edges) / size;
  edges.delete();

  // 2. border uniformity
  let borderSum = 0, borderSq = 0, borderN = 0;
  const gd = gray.data, gw = gray.cols;
  for (let i = 0; i < w; i++) {
    const t = gd[y1 * gw + x1 + i], b = gd[(y2 - 1) * gw + x1 + i];
    borderSum += t + b; borderSq += t * t + b * b; borderN += 2;
  }
  for (let j = 0; j < h; j++) {
    const l = gd[(y1 + j) * gw + x1], r = gd[(y1 + j) * gw + x2 - 1];
    borderSum += l + r; borderSq += l * l + r * r; borderN += 2;
  }
  const borderMean = borderSum / borderN;
  const borderStd = Math.sqrt(Math.max(0, borderSq / borderN - borderMean * borderMean));
  const borderUniformity = 1 - Math.min(borderStd / 80, 1);

  // 3. interior contrast
  const contrast = Math.min(matStd(crop) / 70, 1);

  // 4. aspect fit (gaussian around the nominal plate ratio)
  const aspect = w / h;
  const aspectFit = Math.exp(-(((aspect - DET.PLATE_ASPECT) / 1.6) ** 2));

  // 5. text structure — plates binarise to a balanced minority class
  const otsu = new cv.Mat();
  cv.threshold(crop, otsu, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU);
  let dark = 0;
  for (let i = 0; i < size; i++) if (otsu.data[i] === 0) dark++;
  otsu.delete();
  const darkRatio = dark / size;
  const textStructure = (darkRatio >= 0.06 && darkRatio <= 0.55) ? 1 : 0.30;

  // 6. plate-colour coverage
  const maskCrop = plateMask.roi(new cv.Rect(x, y, w, h));
  const colourCoverage = cv.countNonZero(maskCrop) / Math.max(1, size);

  let score =
    0.30 * Math.min(edgeDensity / 0.10, 1) +
    0.18 * borderUniformity +
    0.18 * contrast +
    0.16 * aspectFit +
    0.18 * Math.min(colourCoverage / 0.6, 1);
  score = Math.max(0, Math.min(1, score)) * textStructure;

  if (score < DET.CONF_THRESHOLD) return null;
  return { bbox: { x1, y1, x2, y2 }, confidence: Math.round(score * 10000) / 10000, quad: null };
}

function snugBox(detection, plateMask) {
  const box = detection.bbox;
  const h = plateMask.rows, w = plateMask.cols;
  const x1 = Math.max(0, Math.floor(box.x1)), y1 = Math.max(0, Math.floor(box.y1));
  const x2 = Math.min(w, Math.ceil(box.x2)), y2 = Math.min(h, Math.ceil(box.y2));
  if (x2 - x1 < 12 || y2 - y1 < 12) return detection;

  const region = plateMask.roi(new cv.Rect(x1, y1, x2 - x1, y2 - y1));
  if (cv.countNonZero(region) < 40) return detection;

  const contours = new cv.MatVector();
  const hierarchy = new cv.Mat();
  cv.findContours(region, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
  if (!contours.size()) { contours.delete(); hierarchy.delete(); return detection; }

  let biggest = null, biggestArea = 0;
  for (let i = 0; i < contours.size(); i++) {
    const a = cv.contourArea(contours.get(i));
    if (a > biggestArea) { biggestArea = a; biggest = contours.get(i); }
  }
  if (biggestArea < 0.25 * region.rows * region.cols) {
    contours.delete(); hierarchy.delete(); return detection;
  }

  const rect = cv.minAreaRect(biggest);
  let rw = rect.size.width, rh = rect.size.height, angle = rect.angle;
  if (rh > rw) { const t = rw; rw = rh; rh = t; angle = (angle + 90) % 180; }
  const aspect = rw / Math.max(1, rh);
  if (aspect < 1.9 || aspect > 7.5) { contours.delete(); hierarchy.delete(); return detection; }

  const pts = rotatedRectPoints(rect.center, { width: rw, height: rh }, angle)
    .map((p) => ({ x: p.x + x1, y: p.y + y1 }));
  const xs = pts.map((p) => p.x), ys = pts.map((p) => p.y);

  const out = {
    ...detection,
    bbox: { x1: Math.min(...xs), y1: Math.min(...ys), x2: Math.max(...xs), y2: Math.max(...ys) },
    quad: orderCorners(pts),
  };
  contours.delete(); hierarchy.delete();
  return out;
}

function expandForPlate(detection, gray, edgeMap, frameWidth) {
  const box = detection.bbox;
  const leftPad = (box.x2 - box.x1) * DET.LEFT_MARGIN;
  const rightPad = (box.x2 - box.x1) * DET.RIGHT_MARGIN;
  const x1 = Math.max(0, box.x1 - leftPad);
  const x2 = Math.min(frameWidth, box.x2 + rightPad);

  if (detection.quad) {
    const left = x1 <= 0 ? 0 : leftPad;
    const right = x2 >= frameWidth ? 0 : rightPad;
    const quad = detection.quad.map((p, i) =>
      i === 0 || i === 3 ? { x: p.x - left, y: p.y } : { x: p.x + right, y: p.y });
    return { ...detection, bbox: { ...box, x1, x2 }, quad };
  }
  return { ...detection, bbox: { ...box, x1, x2 } };
}

/* ----------------------------------------------------------------------
 * Perspective rectification (mirrors pelak/preprocessing/perspective.py)
 * -------------------------------------------------------------------- */

const CANONICAL_HEIGHT = 128;

function dist(a, b) { return Math.hypot(a.x - b.x, a.y - b.y); }

function cropSafe(image, x1, y1, x2, y2, outHeight) {
  const h = image.rows, w = image.cols;
  x1 = Math.max(0, Math.min(Math.floor(x1), w - 1));
  y1 = Math.max(0, Math.min(Math.floor(y1), h - 1));
  x2 = Math.max(x1 + 1, Math.min(Math.ceil(x2), w));
  y2 = Math.max(y1 + 1, Math.min(Math.ceil(y2), h));
  let crop = image.roi(new cv.Rect(x1, y1, x2 - x1, y2 - y1));
  if (crop.cols < 2 || crop.rows < 2) {
    crop = new cv.Mat(8, 40, cv.CV_8UC3, new cv.Scalar(0, 0, 0));
  }
  return resizeToHeight(crop, outHeight);
}

function resizeToHeight(mat, height) {
  if (mat.rows === height) return mat;
  const scale = height / mat.rows;
  const width = Math.max(1, Math.round(mat.cols * scale));
  const interp = scale < 1 ? cv.INTER_AREA : cv.INTER_CUBIC;
  const out = new cv.Mat();
  cv.resize(mat, out, new cv.Size(width, height), 0, 0, interp);
  return out;
}

function rectify(image, quad) {
  const corners = orderCorners(quad);
  const width = Math.max(dist(corners[1], corners[0]), dist(corners[2], corners[3]));
  const height = Math.max(dist(corners[3], corners[0]), dist(corners[2], corners[1]));

  const xs = corners.map((p) => p.x), ys = corners.map((p) => p.y);
  if (width < 4 || height < 4) return cropSafe(image, Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys), CANONICAL_HEIGHT);

  const aspect = width / height;
  if (Math.abs(aspect - DET.PLATE_ASPECT) > 1.8)
    return cropSafe(image, Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys), CANONICAL_HEIGHT);

  const outW = Math.round(CANONICAL_HEIGHT * DET.PLATE_ASPECT);
  const src = cv.matFromArray(4, 1, cv.CV_32FC2, corners.flatMap((p) => [p.x, p.y]));
  const dst = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, outW - 1, 0, outW - 1, CANONICAL_HEIGHT - 1, 0, CANONICAL_HEIGHT - 1]);
  const M = cv.getPerspectiveTransform(src, dst);
  const out = new cv.Mat();
  cv.warpPerspective(image, out, M, new cv.Size(outW, CANONICAL_HEIGHT), cv.INTER_CUBIC, cv.BORDER_REPLICATE);
  src.delete(); dst.delete(); M.delete();
  return out;
}

function rotationAngleDeg(quad) {
  const c = orderCorners(quad);
  return Math.atan2(c[1].y - c[0].y, c[1].x - c[0].x) * 180 / Math.PI;
}

/* ----------------------------------------------------------------------
 * Quality + confidence (mirrors pelak/recognition/*.py)
 * -------------------------------------------------------------------- */

function assessQuality(cropGray, angleDegrees) {
  const h = cropGray.rows, w = cropGray.cols, n = h * w, d = cropGray.data;
  const lap = new cv.Mat();
  cv.Laplacian(cropGray, lap, cv.CV_64F, 1, 1, 0, cv.BORDER_DEFAULT);
  // variance of the laplacian
  let s = 0, sq = 0;
  const ld = lap.data64F;
  for (let i = 0; i < n; i++) { s += ld[i]; sq += ld[i] * ld[i]; }
  lap.delete();
  const mean = s / n;
  const lapVar = sq / n - mean * mean;
  const sharpness = Math.max(0, Math.min(1, lapVar / 400));

  let sum = 0, sumSq = 0, clipped = 0;
  for (let i = 0; i < n; i++) {
    const v = d[i];
    sum += v; sumSq += v * v;
    if (v <= 2 || v >= 253) clipped++;
  }
  const bMean = sum / n;
  const bStd = Math.sqrt(Math.max(0, sumSq / n - bMean * bMean));
  const brightness = bMean / 255;
  const contrast = Math.max(0, Math.min(1, bStd / 64));

  const brightnessFit = 1 - Math.min(Math.abs(brightness - 0.55) / 0.55, 1);
  return {
    overall: (sharpness + brightnessFit + contrast) / 3,
    angle: angleDegrees,
  };
}

function aggregateConfidence(detection, ocr, parsing, quality) {
  const base = 0.20 * detection + 0.45 * ocr + 0.35 * parsing;
  const qualityFactor = 0.75 + 0.25 * Math.max(0, Math.min(1, quality));
  return Math.max(0, Math.min(1, base * qualityFactor));
}

/* ----------------------------------------------------------------------
 * Full pipeline (mirrors pelak/pipeline/image.py stage order)
 * -------------------------------------------------------------------- */

function cleanBorders(gray, pixels = 2) {
  const h = gray.rows, w = gray.cols, d = gray.data;
  for (let x = 0; x < w; x++) { d[x] = 0; d[(h - 1) * w + x] = 0; }
  for (let y = 0; y < h; y++) { d[y * w] = 0; d[y * w + w - 1] = 0; }
}

function recognise(imageBGR) {
  const t0 = performance.now();

  const detections = detectPlates(imageBGR);
  const detMs = performance.now() - t0;

  const plates = [];
  let ocrMs = 0;

  for (const det of detections) {
    const tOcr = performance.now();

    // rectify (or crop) to a canonical 128-px-high plate image
    let crop;
    if (det.quad) crop = rectify(imageBGR, det.quad);
    else crop = cropSafe(imageBGR, det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2, CANONICAL_HEIGHT);

    const angle = det.quad ? rotationAngleDeg(det.quad) : 0;

    // quality is assessed on the 128-px crop (same stage order as Python)
    const grayCrop = new cv.Mat();
    cv.cvtColor(crop, grayCrop, cv.COLOR_BGR2GRAY);
    const quality = assessQuality(grayCrop, angle);

    // prepare for OCR: grayscale → resize to 96 px (matches default profile) → clean borders
    const prepared = resizeToHeight(grayCrop, 96);
    if (prepared !== grayCrop) grayCrop.delete();
    cleanBorders(prepared);
    const ocr = ocrRead(prepared);
    ocrMs += performance.now() - tOcr;
    prepared.delete();

    // parse zones
    const mainChars = ocr.characters.filter((c) => c.zone === "main").map((c) => c.char).join("");
    const provChars = ocr.characters.filter((c) => c.zone === "province").map((c) => c.char).join("");
    const parsed = parsePlate(mainChars, provChars);

    const final = aggregateConfidence(det.confidence, ocr.confidence, parsed.parserConfidence, quality.overall);

    plates.push({ det, parsed, ocr, quality, final, crop });
  }

  // grammar-valid readings first, then by confidence (same ranking as Python)
  const rank = { valid: 0, uncertain: 1, invalid: 2 };
  plates.sort((a, b) => (rank[a.parsed.validation] - rank[b.parsed.validation]) || (b.final - a.final));

  return { plates, timings: { detection: detMs, ocr: ocrMs, total: performance.now() - t0 } };
}

/* ----------------------------------------------------------------------
 * UI
 * -------------------------------------------------------------------- */

const $ = (sel) => document.querySelector(sel);
const dropEl = $("#drop"), fileEl = $("#file");
const resultsEl = $("#results"), canvasEl = $("#canvas"), platesEl = $("#plates");
const bootEl = $("#boot"), bootMsg = $("#boot-msg");

let currentImage = null;   // HTMLImageElement
let busy = false;

dropEl.addEventListener("click", () => fileEl.click());
dropEl.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") fileEl.click(); });
["dragenter", "dragover"].forEach((ev) =>
  dropEl.addEventListener(ev, (e) => { e.preventDefault(); dropEl.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) =>
  dropEl.addEventListener(ev, (e) => { e.preventDefault(); dropEl.classList.remove("drag"); }));
dropEl.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files?.[0];
  if (file) handleFile(file);
});
fileEl.addEventListener("change", () => {
  if (fileEl.files?.[0]) handleFile(fileEl.files[0]);
  fileEl.value = "";
});

for (const chip of document.querySelectorAll(".chip")) {
  chip.addEventListener("click", () => handleSample(chip.dataset.sample));
}

function handleFile(file) {
  if (!/^image\//.test(file.type)) {
    flashMessage("این فایل تصویر نیست — JPG، PNG یا WebP بدهید");
    return;
  }
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => { URL.revokeObjectURL(url); runPipeline(img, file.name); };
  img.onerror = () => { URL.revokeObjectURL(url); flashMessage("تصویر خوانده نشد"); };
  img.src = url;
}

async function handleSample(id) {
  const img = new Image();
  img.onload = () => runPipeline(img, `sample_${id}.jpg`);
  img.src = `assets/samples/sample_${id}.jpg`;
}

function flashMessage(text) {
  bootMsg.textContent = text;
  bootEl.querySelector(".boot-sub").textContent = "";
  bootEl.classList.remove("done");
  setTimeout(() => bootEl.classList.add("done"), 1800);
}

function runPipeline(img, name) {
  if (busy || !window.cv) return;
  busy = true;
  currentImage = img;

  requestAnimationFrame(() => {
    let result, imageBGR = null;
    try {
      const rgba = cv.imread(img);
      imageBGR = new cv.Mat();
      cv.cvtColor(rgba, imageBGR, cv.COLOR_RGBA2BGR);
      rgba.delete();
      result = recognise(imageBGR);
    } catch (err) {
      console.error(err);
      flashMessage("خطا در پردازش تصویر");
      busy = false;
      return;
    }
    renderResults(img, name, result, imageBGR);
    busy = false;
  });
}

function renderResults(img, name, result, imageBGR) {
  resultsEl.hidden = false;

  // annotated image: photo + boxes on a canvas, then Persian labels via ctx
  const W = img.naturalWidth, H = img.naturalHeight;
  canvasEl.width = W; canvasEl.height = H;
  const ctx = canvasEl.getContext("2d");
  ctx.drawImage(img, 0, 0);

  const scale = canvasEl.clientWidth ? (canvasEl.clientWidth / W) : 1;
  const plateH = result.plates.length
    ? Math.max(...result.plates.map((p) => p.det.bbox.y2 - p.det.bbox.y1)) : 40;
  const fontPx = Math.round(Math.max(16, Math.min(42, plateH * 0.42 * scale)));

  for (const p of result.plates) {
    const { x1, y1, x2, y2 } = p.det.bbox;
    ctx.strokeStyle = "#00c850";
    ctx.lineWidth = Math.max(2, Math.round(2 * scale));
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    // label: Persian plate + confidence (the browser shapes Persian for us)
    const label = `${toPersianDisplay(canonicalOf(p.parsed))}  ${(p.final * 100).toFixed(0)}%`;
    ctx.direction = "rtl";
    ctx.textAlign = "left";
    ctx.font = `700 ${fontPx}px Vazirmatn, sans-serif`;
    const m = ctx.measureText(label);
    const boxH = Math.round(fontPx * 1.4);
    const boxW = m.width + 10;
    let top = Math.round(y1 - boxH - 4 * scale);
    if (top < 0) top = Math.round(y2 + 4 * scale);
    ctx.fillStyle = "#000";
    ctx.fillRect(x1, top, boxW, boxH);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, x1 + 5, top + boxH - Math.round(boxH * 0.22));
  }

  $("#canvas-meta").textContent =
    `${name} — detection ${result.timings.detection.toFixed(0)} ms · ` +
    `ocr ${result.timings.ocr.toFixed(0)} ms · total ${result.timings.total.toFixed(0)} ms ` +
    `(${W}×${H}, client-side)`;

  // plate cards
  platesEl.innerHTML = "";
  if (!result.plates.length) {
    const div = document.createElement("div");
    div.className = "no-plates";
    div.textContent = "هیچ پلاکی پیدا نشد — نور، زاویه و فاصله را عوض کنید و دوباره امتحان کنید.";
    platesEl.appendChild(div);
    return;
  }

  for (const p of result.plates) {
    const card = document.createElement("div");
    card.className = "plate-card";

    const canonical = canonicalOf(p.parsed);
    const persian = toPersianDisplay(canonical);
    const provinces = p.parsed.provinceNames.length
      ? p.parsed.provinceNames.join("، ") : "—";

    // plate crop (from the rectified color crop)
    const cropCanvas = document.createElement("canvas");
    cropCanvas.width = p.crop.cols; cropCanvas.height = p.crop.rows;
    cv.imshow(cropCanvas, p.crop);
    cropCanvas.className = "plate-crop";

    const confRows = p.ocr.characters.map((c) => `
      <div class="conf-row">
        <span>${c.char}</span>
        <div class="conf-track"><div class="conf-fill" style="width:${(c.score * 100).toFixed(0)}%"></div></div>
        <span class="conf-val">${(c.score * 100).toFixed(0)}%</span>
      </div>`).join("");

    card.innerHTML = `
      <div class="plate-read">
        <span class="plate-text">${persian}</span>
      </div>
      <div class="plate-canonical">${canonical || "—"}</div>
      <div class="badges">
        <span class="badge ${p.parsed.validation}">${
          p.parsed.validation === "valid" ? "معتبر" : p.parsed.validation === "uncertain" ? "نامشخص" : "نامعتبر"
        }</span>
        <span class="badge type">${PLATE_TYPE_FA[p.parsed.plateType] ?? p.parsed.plateType}</span>
      </div>
    `;
    card.appendChild(cropCanvas);
    card.insertAdjacentHTML("beforeend", `
      <div class="kv">اطمینان نهایی: <b>${(p.final * 100).toFixed(1)}%</b> · زاویه: <b>${p.quality.angle.toFixed(1)}°</b></div>
      <div class="kv">استان‌های محتمل: <b>${provinces}</b></div>
      ${confRows ? `<div class="conf-bars">${confRows}</div>` : ""}
    `);
    platesEl.appendChild(card);

    // free the crop mats after rendering
    p.crop.delete();
  }

  imageBGR.delete();
  resultsEl.scrollIntoView({ behavior: "smooth", block: "start" });
}

function canonicalOf(parsed) {
  if (!parsed.twoDigit || !parsed.letter) return "";
  return `${parsed.twoDigit}${parsed.letter}${parsed.threeDigit}-${parsed.provinceCode}`;
}

/* ----------------------------------------------------------------------
 * Boot
 * -------------------------------------------------------------------- */

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src; s.async = true;
    s.onload = () => resolve();
    s.onerror = () => reject(new Error(`failed to load ${src}`));
    document.head.appendChild(s);
  });
}

// resolve once the WASM module is actually usable (cv.Mat defined)
function waitForOpenCV(timeoutMs = 90000) {
  return new Promise((resolve, reject) => {
    const started = Date.now();
    const timer = setInterval(() => {
      if (window.cv && typeof cv.Mat === "function" &&
          typeof cv.matFromArray === "function") {
        clearInterval(timer);
        resolve();
      } else if (Date.now() - started > timeoutMs) {
        clearInterval(timer);
        reject(new Error("opencv.js init timeout"));
      }
    }, 120);
  });
}

(async () => {
  try {
    // OpenCV.js — official build mirrored on jsDelivr, version-pinned
    await loadScript("https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.10.0-release.1/dist/opencv.min.js");
    bootMsg.textContent = "در حال راه‌اندازی OpenCV …";
    await waitForOpenCV();
    bootMsg.textContent = "در حال ساخت قالب‌های OCR …";
    await buildTemplateBanks();
    bootEl.classList.add("done");
  } catch (err) {
    console.error(err);
    bootMsg.textContent = "بارگذاری OpenCV.js ناموفق بود — اتصال اینترنت لازم است";
    bootEl.querySelector(".boot-sub").textContent = "";
  }
})();
