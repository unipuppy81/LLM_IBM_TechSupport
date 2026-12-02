$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$ui = Join-Path $project 'scripts/agent/chat_ui'
$docs = Join-Path $project 'docs/third_party'
$version = '15.0.3'
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ('ibm-ui-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
    & npm.cmd pack "markdown-it@$version" --ignore-scripts --pack-destination $tmp
    if ($LASTEXITCODE -ne 0) { throw 'npm pack failed' }
    & tar.exe -xf (Join-Path $tmp "markdown-it-$version.tgz") -C $tmp
    if ($LASTEXITCODE -ne 0) { throw 'Package extraction failed' }
    $pkg = Join-Path $tmp 'package'
    $meta = Get-Content (Join-Path $pkg 'package.json') -Raw | ConvertFrom-Json
    if ($meta.name -ne 'markdown-it' -or $meta.version -ne $version) { throw 'Unexpected package name/version' }
    $source = Join-Path $pkg 'dist/browser/markdown-it.umd.min.js'
    if (-not (Test-Path -LiteralPath $source)) { throw 'Expected standalone browser bundle missing' }
    # Test actual UMD browser code in a separate VM before installing it.
    $env:IBM_UI_TEST_BUNDLE = $source
    $env:IBM_UI_TEST_APP = Join-Path $ui 'chat_workspace.js'
    @'
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const ctx = vm.createContext({});
vm.runInContext(fs.readFileSync(process.env.IBM_UI_TEST_BUNDLE, 'utf8'), ctx);
assert.equal(typeof ctx.markdownit, 'function');
const {createAnswerRenderer} = require(process.env.IBM_UI_TEST_APP);
const render = createAnswerRenderer(ctx.markdownit);
assert.match(render('**bold**'), /<strong>bold<\/strong>/);
assert.match(render('```sh\necho ok\n```'), /<pre><code/);
assert.match(render('| A | B |\n|---|---|\n| 1 | 2 |'), /<table>/);
assert.doesNotMatch(render('<img src=x onerror=alert(1)>'), /<img\b/i);
assert.doesNotMatch(render('[x](javascript:alert(1)) ![x](https://example.com/a) <https://example.com>'), /<(?:a|img)\b/i);
console.log('PASS: real markdown-it rendering and HTML/link/image restrictions');
'@ | & node.exe
    if ($LASTEXITCODE -ne 0) { throw 'Markdown-it smoke test failed; existing asset not replaced' }
    New-Item -ItemType Directory -Force -Path $docs | Out-Null
    Copy-Item -LiteralPath (Join-Path $pkg 'LICENSE') -Destination (Join-Path $docs 'markdown-it.LICENSE.txt') -Force
    Copy-Item -LiteralPath $source -Destination (Join-Path $ui 'markdown-it.min.js') -Force
    Get-FileHash -Algorithm SHA256 (Join-Path $ui 'markdown-it.min.js')
    Write-Host "PASS: markdown-it@$version installed locally (no CDN or Node runtime required)"
} finally {
    Remove-Item Env:IBM_UI_TEST_BUNDLE,Env:IBM_UI_TEST_APP -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $tmp -Recurse -Force
}
