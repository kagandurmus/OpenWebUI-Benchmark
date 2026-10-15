import http from 'k6/http';
import { check, sleep } from 'k6';

// 1. Read secrets.txt and immediately strip all Windows carriage returns (\r)
const secretsFile = open('./secrets.txt').replace(/\r/g, '');

function parseSecret(key) {
  const lines = secretsFile.split('\n');
  for (const line of lines) {
    const trimmed = line.trim();
    if (trimmed.startsWith(key)) {
      const parts = trimmed.split('=');
      if (parts.length >= 2) {
        const rawValue = parts.slice(1).join('=').trim();
        // Strip surrounding quotes and any leftover whitespace
        return rawValue.replace(/^["']|["']$/g, '').trim();
      }
    }
  }
  throw new Error(`${key} not found in secrets.txt`);
}

// Cleanly remove any trailing slashes from BASE_URL
const BASE_URL = 'http://workshop.ucc.cit.tum.de:5001/v1'; // parseSecret('BASE_URL').replace(/\/+$/, '');
//const API_KEY = parseSecret('API_KEY');

// Select your model:
// "openai/gpt-oss-120b" || "ibm-granite/granite-4.2-8b" || "Qwen3/Qwen3" || "google/gemma-4-26B-A4B-it"
const MODEL = 'models/granite-3.1-2b-instruct-Q5_K_M.gguf'; // openai/gpt-oss-120b

// 2. Configure the 10-VU Load Profile
export const options = {
  stages: [
    { duration: '15s', target: 10 }, // Ramp up to 10 concurrent users over 15 seconds
    { duration: '2m', target: 10 },  // Hold at 10 concurrent users for 2 minutes
    { duration: '15s', target: 0 },  // Ramp down cleanly
  ],
  thresholds: {
    http_req_failed: ['rate<0.05'],      // Less than 5% of requests should fail
    http_req_duration: ['p(95)<60000'],  // 95% of completions must finish within 60s
  },
};

// 3. Virtual User Behavior
export default function () {
  const url = `${BASE_URL}/chat/completions`;

  const payload = JSON.stringify({
    model: MODEL,
    messages: [
      { role: 'system', content: 'You are a helpful assistant.' },
      { role: 'user', content: 'Explain how load balancing works in three concise paragraphs.' }
    ],
    max_tokens: 250,
    stream: false,
  });

  const params = {
    headers: {
      'Content-Type': 'application/json',
      // 'Authorization': `Bearer ${API_KEY}`,
    },
    timeout: '180s',
  };

  const res = http.post(url, payload, params);

  // If it fails, print single-line JSON so PowerShell never hides the text
  if (res.status !== 200) {
    console.log(JSON.stringify({
      debug_status: res.status,
      tested_url: url,
      // key_length: API_KEY.length,
      response_preview: res.body ? res.body.replace(/\s+/g, ' ').substring(0, 200) : 'empty'
    }));
  }

  check(res, {
    'status is 200': (r) => r.status === 200,
    'valid completion returned': (r) => {
      try {
        const body = r.json();
        return body.choices && body.choices.length > 0;
      } catch (e) {
        return false;
      }
    },
  });

  sleep(1);
}