const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

test("frontend API default points to backend port 5001", () => {
  const apiPath = path.join(__dirname, "..", "lib", "api.js");
  const source = fs.readFileSync(apiPath, "utf8");
  assert.match(source, /127\.0\.0\.1:5001\/api/);
});

test("frontend env example points to backend port 5001", () => {
  const envPath = path.join(__dirname, "..", ".env.local.example");
  const source = fs.readFileSync(envPath, "utf8");
  assert.match(source, /127\.0\.0\.1:5001\/api/);
});
