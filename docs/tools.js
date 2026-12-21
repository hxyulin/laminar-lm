// Client-side executable tools for laminar-lm-458m-agent GitHub Pages demo.
// Schemas stay concise and example-free to match the model's Hermes/Glaive GRPO training distribution.

export const TOOL_SYSTEM_PREFIX =
  'You are a helpful, honest assistant. You have access to the following tools inside <tools> </tools>. ' +
  'When a tool is needed, respond with one or more <tool_call>{"name": "...", "arguments": {...}}</tool_call> blocks. ' +
  'If no tool is needed, answer directly. If you do not know a fact and no tool can look it up, say you are not sure instead of guessing.';

export const CHAT_SYSTEM_PROMPT =
  'You are a helpful, concise, and honest assistant. ' +
  'Think step by step inside <|think|>...</|think|> when solving math or logic problems. ' +
  'If you are unsure of a factual question, admit you do not know rather than guessing.';

export const TOOL_DEFINITIONS = [
  {
    name: 'calculate',
    description: 'Evaluate a mathematical expression and return the exact numeric result.',
    parameters: {
      type: 'object',
      properties: {
        expression: { type: 'string', description: 'Mathematical expression to evaluate' },
      },
      required: ['expression'],
    },
  },
  {
    name: 'get_weather',
    description: 'Get the current weather conditions and temperature for a city.',
    parameters: {
      type: 'object',
      properties: {
        location: { type: 'string', description: 'The city name' },
      },
      required: ['location'],
    },
  },
  {
    name: 'convert_units',
    description: 'Convert a numeric value between units of temperature, length, weight, data, or speed.',
    parameters: {
      type: 'object',
      properties: {
        value: { type: 'number', description: 'Numeric amount to convert' },
        from_unit: { type: 'string', description: 'Source unit' },
        to_unit: { type: 'string', description: 'Target unit' },
      },
      required: ['value', 'from_unit', 'to_unit'],
    },
  },
  {
    name: 'get_current_time',
    description: 'Get the current date and local time for a city or timezone.',
    parameters: {
      type: 'object',
      properties: {
        timezone: { type: 'string', description: 'City or IANA timezone name' },
      },
      required: ['timezone'],
    },
  },
  {
    name: 'wikipedia_search',
    description: 'Search Wikipedia for factual information and return a concise summary.',
    parameters: {
      type: 'object',
      properties: {
        query: { type: 'string', description: 'Search topic or entity name' },
      },
      required: ['query'],
    },
  },
  {
    name: 'generate_random_number',
    description: 'Generate a random integer between min and max inclusive.',
    parameters: {
      type: 'object',
      properties: {
        min: { type: 'integer', description: 'Minimum integer value' },
        max: { type: 'integer', description: 'Maximum integer value' },
      },
      required: ['min', 'max'],
    },
  },
];

const TOOL_HINTS = {
  get_weather: /\b(weather|temperature|forecast|rain|sunny|humid|wind|climate|hot|cold|degrees?\s+in)\b/i,
  calculate: /(\d\s*[\+\-\*\/\^×÷]\s*\d|\b(calculate|compute|evaluate|sqrt|sin|cos|tan|log|multiply|divide|sum|product|expression|math)\b)/i,
  convert_units: /\b(convert|fahrenheit|celsius|kelvin|miles?|km|kilometers?|meters?|feet|foot|inches?|kg|kilograms?|pounds?|lbs?|oz|ounces?|mb|gb|tb|mph|km\/h)\b/i,
  get_current_time: /\b(time|clock|date|today|timezone|hour|what time|current time)\b/i,
  wikipedia_search: /\b(wiki|wikipedia|search|look up|lookup|who (is|was|invented|discovered|founded)|biography|history of|summarize)\b/i,
  generate_random_number: /\b(random|roll|dice|pick a number|between \d+ and \d+)\b/i,
};

export function selectToolsForPrompt(enabledToolNames, userText, autoNarrow = true) {
  const active = TOOL_DEFINITIONS.filter((t) => enabledToolNames.has(t.name));
  if (!autoNarrow || active.length <= 2) return active;
  const matched = active.filter((t) => TOOL_HINTS[t.name]?.test(userText || ''));
  if (matched.length > 0) return matched.slice(0, 2);
  return active;
}

export function buildSystemPrompt(enabledToolNames, userText = '', autoNarrow = true) {
  const active = selectToolsForPrompt(enabledToolNames, userText, autoNarrow);
  if (active.length === 0) return CHAT_SYSTEM_PROMPT;
  return `${TOOL_SYSTEM_PREFIX}\n<tools>\n${JSON.stringify(active)}\n</tools>`;
}

export function extractToolCalls(text) {
  const calls = [];
  const re = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/g;
  let m;
  while ((m = re.exec(text)) !== null) {
    try {
      const obj = JSON.parse(m[1].trim());
      if (obj && typeof obj.name === 'string') {
        calls.push({
          name: obj.name,
          arguments: obj.arguments && typeof obj.arguments === 'object' ? obj.arguments : {},
        });
      }
    } catch {
      // ignore malformed block
    }
  }
  return calls;
}

// Safe recursive-descent math expression evaluator (zero eval/Function)
function evalMathExpr(exprRaw) {
  const expr = String(exprRaw).replace(/\*\*/g, '^').replace(/×/g, '*').replace(/÷/g, '/');
  let pos = 0;

  function skipWs() {
    while (pos < expr.length && /\s/.test(expr[pos])) pos++;
  }
  function parseExpr() {
    let val = parseTerm();
    while (true) {
      skipWs();
      if (expr[pos] === '+') { pos++; val += parseTerm(); }
      else if (expr[pos] === '-') { pos++; val -= parseTerm(); }
      else break;
    }
    return val;
  }
  function parseTerm() {
    let val = parsePower();
    while (true) {
      skipWs();
      if (expr[pos] === '*') { pos++; val *= parsePower(); }
      else if (expr[pos] === '/') { pos++; val /= parsePower(); }
      else if (expr[pos] === '%') { pos++; val %= parsePower(); }
      else break;
    }
    return val;
  }
  function parsePower() {
    let base = parseUnary();
    skipWs();
    if (expr[pos] === '^') {
      pos++;
      const exp = parsePower();
      return Math.pow(base, exp);
    }
    return base;
  }
  function parseUnary() {
    skipWs();
    if (expr[pos] === '+') { pos++; return parseUnary(); }
    if (expr[pos] === '-') { pos++; return -parseUnary(); }
    return parsePrimary();
  }
  function parsePrimary() {
    skipWs();
    if (expr[pos] === '(') {
      pos++;
      const val = parseExpr();
      skipWs();
      if (expr[pos] !== ')') throw new Error('Missing closing parenthesis');
      pos++;
      return val;
    }
    const numMatch = expr.slice(pos).match(/^(\d+(\.\d+)?|\.\d+)([eE][+-]?\d+)?/);
    if (numMatch) {
      pos += numMatch[0].length;
      return parseFloat(numMatch[0]);
    }
    const idMatch = expr.slice(pos).match(/^[a-zA-Z_][a-zA-Z0-9_]*/);
    if (idMatch) {
      const name = idMatch[0].toLowerCase();
      pos += idMatch[0].length;
      if (name === 'pi') return Math.PI;
      if (name === 'e') return Math.E;
      skipWs();
      if (expr[pos] !== '(') throw new Error(`Unknown identifier: ${name}`);
      pos++;
      const args = [parseExpr()];
      while (true) {
        skipWs();
        if (expr[pos] === ',') { pos++; args.push(parseExpr()); }
        else break;
      }
      skipWs();
      if (expr[pos] !== ')') throw new Error(`Missing ) for ${name}`);
      pos++;
      const fns = {
        sqrt: (a) => Math.sqrt(a),
        abs: (a) => Math.abs(a),
        sin: (a) => Math.sin(a),
        cos: (a) => Math.cos(a),
        tan: (a) => Math.tan(a),
        log: (a) => Math.log10(a),
        log10: (a) => Math.log10(a),
        ln: (a) => Math.log(a),
        exp: (a) => Math.exp(a),
        floor: (a) => Math.floor(a),
        ceil: (a) => Math.ceil(a),
        round: (a) => Math.round(a),
        pow: (a, b) => Math.pow(a, b),
        min: (...a) => Math.min(...a),
        max: (...a) => Math.max(...a),
      };
      if (!fns[name]) throw new Error(`Unsupported function: ${name}`);
      return fns[name](...args);
    }
    throw new Error(`Unexpected token at position ${pos}`);
  }

  const out = parseExpr();
  skipWs();
  if (pos !== expr.length) throw new Error(`Trailing characters: ${expr.slice(pos)}`);
  if (!Number.isFinite(out)) throw new Error('Result is not finite');
  return Math.round(out * 1e10) / 1e10;
}

function convertUnits(value, fromRaw, toRaw) {
  const v = Number(value);
  if (!Number.isFinite(v)) return { error: 'Invalid numeric value' };
  const norm = (u) => {
    const s = String(u || '').trim().toLowerCase().replace(/°/g, '');
    return s === 'celsius' ? s : s.replace(/s$/, '');
  };
  const f = norm(fromRaw);
  const t = norm(toRaw);

  const tempAlias = { c: 'c', celsius: 'c', f: 'f', fahrenheit: 'f', k: 'k', kelvin: 'k' };
  if (tempAlias[f] && tempAlias[t]) {
    let c = v;
    if (tempAlias[f] === 'f') c = (v - 32) * (5 / 9);
    else if (tempAlias[f] === 'k') c = v - 273.15;
    let out = c;
    if (tempAlias[t] === 'f') out = c * (9 / 5) + 32;
    else if (tempAlias[t] === 'k') out = c + 273.15;
    return { value: v, from_unit: fromRaw, to_unit: toRaw, result: Math.round(out * 10000) / 10000 };
  }

  const tables = [
    { m: 1, meter: 1, km: 1000, kilometer: 1000, cm: 0.01, centimeter: 0.01, mm: 0.001, mi: 1609.344, mile: 1609.344, ft: 0.3048, foot: 0.3048, feet: 0.3048, in: 0.0254, inch: 0.0254, yd: 0.9144, yard: 0.9144 },
    { g: 1, gram: 1, kg: 1000, kilogram: 1000, mg: 0.001, lb: 453.59237, pound: 453.59237, oz: 28.349523125, ounce: 28.349523125 },
    { b: 1, byte: 1, kb: 1e3, mb: 1e6, gb: 1e9, tb: 1e12, kib: 1024, mib: 1048576, gib: 1073741824, tib: 1099511627776 },
    { 'm/s': 1, ms: 1, kmh: 1 / 3.6, 'km/h': 1 / 3.6, kph: 1 / 3.6, mph: 0.44704, knot: 0.514444 },
  ];
  for (const tbl of tables) {
    if (tbl[f] && tbl[t]) {
      const res = (v * tbl[f]) / tbl[t];
      return { value: v, from_unit: fromRaw, to_unit: toRaw, result: Math.round(res * 100000) / 100000 };
    }
  }
  return { error: `Unsupported conversion from '${fromRaw}' to '${toRaw}'` };
}

const CITY_TZ = {
  tokyo: 'Asia/Tokyo',
  london: 'Europe/London',
  paris: 'Europe/Paris',
  berlin: 'Europe/Berlin',
  'new york': 'America/New_York',
  nyc: 'America/New_York',
  'san francisco': 'America/Los_Angeles',
  sf: 'America/Los_Angeles',
  seattle: 'America/Los_Angeles',
  'los angeles': 'America/Los_Angeles',
  chicago: 'America/Chicago',
  singapore: 'Asia/Singapore',
  shanghai: 'Asia/Shanghai',
  beijing: 'Asia/Shanghai',
  seoul: 'Asia/Seoul',
  sydney: 'Australia/Sydney',
  utc: 'UTC',
  gmt: 'UTC',
};

const WMO_CODES = {
  0: 'Clear sky', 1: 'Mainly clear', 2: 'Partly cloudy', 3: 'Overcast',
  45: 'Fog', 48: 'Depositing rime fog',
  51: 'Light drizzle', 53: 'Moderate drizzle', 55: 'Dense drizzle',
  61: 'Slight rain', 63: 'Moderate rain', 65: 'Heavy rain',
  71: 'Slight snow', 73: 'Moderate snow', 75: 'Heavy snow',
  80: 'Rain showers', 81: 'Moderate rain showers', 82: 'Violent rain showers',
  95: 'Thunderstorm',
};

export async function executeTool(call) {
  const args = call.arguments || {};
  try {
    switch (call.name) {
      case 'calculate': {
        const expr = args.expression ?? args.expr ?? args.formula ?? '';
        const result = evalMathExpr(expr);
        return { expression: expr, result };
      }
      case 'convert_units': {
        return convertUnits(
          args.value ?? args.amount,
          args.from_unit ?? args.from ?? args.source_unit,
          args.to_unit ?? args.to ?? args.target_unit,
        );
      }
      case 'generate_random_number': {
        const lo = Math.ceil(Number(args.min ?? args.min_value ?? 1));
        const hi = Math.floor(Number(args.max ?? args.max_value ?? 100));
        if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi < lo) {
          return { error: `Invalid range [${lo}, ${hi}]` };
        }
        const buf = new Uint32Array(1);
        crypto.getRandomValues(buf);
        const val = lo + (buf[0] % (hi - lo + 1));
        return { min: lo, max: hi, random_number: val };
      }
      case 'get_current_time': {
        const raw = String(args.timezone ?? args.city ?? args.location ?? 'UTC').trim();
        const tz = CITY_TZ[raw.toLowerCase()] || raw;
        const now = new Date();
        const fmt = new Intl.DateTimeFormat('en-US', {
          timeZone: tz,
          dateStyle: 'full',
          timeStyle: 'long',
        });
        return { timezone: tz, current_time: fmt.format(now) };
      }
      case 'get_weather': {
        const city = String(args.city ?? args.location ?? '').trim();
        if (!city) return { error: 'Missing city name' };
        const geoRes = await fetch(
          `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(city)}&count=1&language=en&format=json`,
        );
        const geo = await geoRes.json();
        const place = geo.results && geo.results[0];
        if (!place) return { error: `City not found: ${city}` };
        const wRes = await fetch(
          `https://api.open-meteo.com/v1/forecast?latitude=${place.latitude}&longitude=${place.longitude}&current=temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code&timezone=auto`,
        );
        const w = await wRes.json();
        const cur = w.current;
        const c = cur.temperature_2m;
        return {
          location: `${place.name}, ${place.country}`,
          condition: WMO_CODES[cur.weather_code] || `WMO code ${cur.weather_code}`,
          temperature_c: c,
          temperature_f: Math.round((c * 9 / 5 + 32) * 10) / 10,
          feels_like_c: cur.apparent_temperature,
          humidity_pct: cur.relative_humidity_2m,
          wind_kmh: cur.wind_speed_10m,
        };
      }
      case 'wikipedia_search': {
        const query = String(args.query ?? args.topic ?? '').trim();
        if (!query) return { error: 'Missing search query' };
        const searchRes = await fetch(
          `https://en.wikipedia.org/w/api.php?action=opensearch&search=${encodeURIComponent(query)}&limit=1&namespace=0&format=json&origin=*`,
        );
        const searchData = await searchRes.json();
        const title = searchData[1] && searchData[1][0];
        if (!title) return { query, summary: 'No matching Wikipedia article found.' };
        const sumRes = await fetch(
          `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(title.replace(/ /g, '_'))}`,
        );
        const sumData = await sumRes.json();
        return {
          title: sumData.title || title,
          summary: (sumData.extract || '').slice(0, 650),
          url: sumData.content_urls?.desktop?.page || '',
        };
      }
      default:
        return { error: `Unknown tool: ${call.name}` };
    }
  } catch (err) {
    return { error: String(err?.message || err) };
  }
}
