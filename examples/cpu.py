from importlib.metadata import version
from pathlib import Path

import pyfastlanes as fls

source = Path("csv-input")
source.mkdir(exist_ok=True)
(source / "schema.json").write_text('{"columns":[{"name":"value","type":"FLS_I32"}]}')
values = [100000 + (i * 71) % 112103 for i in range(2051)]
(source / "data.csv").write_text("".join(f"{v}\n" for v in values))

writer = fls.connect()
writer.inline_footer().read_csv(source).to_fls("numbers.fls")
reader = fls.connect()
table = reader.read_fls("numbers.fls")
table.to_csv("decoded.csv")
decoded = [int(line) for line in Path("decoded.csv").read_text().splitlines()]
assert decoded == values
print("wheel", version("pyfastlanes"), "core", fls.get_version(), "rows", len(decoded))
