import sys
from pathlib import Path

output, *sources = map(Path, sys.argv[1:])
ordered = sorted(sources, key=lambda item: (not item.name.startswith('soft_'), item.name))
parts = ['#include <metal_stdlib>', 'using namespace metal;']
soft_parts = ['#include <metal_stdlib>', 'using namespace metal;']
for path in ordered:
    text = path.read_text(encoding='utf-8')
    parts.extend([f'#line 1 "{path.name}"', text])
    if path.name.startswith('soft_'):
        soft_parts.extend([f'#line 1 "{path.name}"', text])
out = (
    'constexpr char source[] = R"MSL(\n' + '\n'.join(parts) + '\n)MSL";\n'
    'constexpr char softMathPreamble[] = R"MSL(\n' + '\n'.join(soft_parts) + '\n)MSL";\n'
)
output.write_text(out, encoding='utf-8')
