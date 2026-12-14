from pathlib import Path
import sys
import ezdxf


DXF_FILES = [
    Path("output/resonator_design.dxf"),
    Path("output/resonator_design_COMSOL.dxf"),
]

for dxf_file in DXF_FILES:
    if not dxf_file.exists():
        print(f"ERROR: DXF file does not exist: {dxf_file}")
        sys.exit(1)

    try:
        doc = ezdxf.readfile(dxf_file)

    except Exception as exc:
        print(f"ERROR: DXF cannot be opened: {dxf_file}")
        print(exc)
        sys.exit(1)

    msp = doc.modelspace()

    entities = list(msp)

    if len(entities) == 0:
        print(f"ERROR: DXF contains no geometry: {dxf_file}")
        sys.exit(1)

    print(f"DXF validation passed: {dxf_file}")
    print(f"Number of entities: {len(entities)}")
