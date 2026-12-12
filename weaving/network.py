"""Build a continuous auxiliary lane with explicit, exclusive exit connections."""
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "weaving"
ROAD = json.loads((CONFIG / "road.json").read_text(encoding="utf-8"))
LINKS = {("entry", 0, "weave", 0), ("weave", 0, "exit", 0)}
for i in range(3):
    LINKS.update({("up", i, "weave", i + 1), ("weave", i + 1, "down", i)})


def build_network(folder, length):
    """Create a standalone net in a caller-owned directory before starting workers."""
    if length not in ROAD["lengths_m"]:
        raise ValueError(f"Unsupported weaving length: {length}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    w = ROAD["width_m"]
    u, d, r = ROAD["upstream_m"], ROAD["downstream_m"], ROAD["ramp_m"]
    y = -3.5 * w
    nodes, edges, links = ET.Element("nodes"), ET.Element("edges"), ET.Element("connections")
    for name, x, height in (("west", -u, 0), ("start", 0, 0), ("end", length, 0),
                            ("east", length + d, 0), ("on", -r, y - 36),
                            ("off", length + r, y - 36)):
        node = ET.SubElement(nodes, "node", id=name, x=str(x), y=str(height), type="priority")
        if name in ("start", "end"):
            # Align lane endpoints even when a ramp runs parallel to the mainline.
            node.set("shape", f"{x-0.1},1 {x+0.1},1 {x+0.1},-16 {x-0.1},-16")

    def edge(name, a, b, lanes, meters, shape=None):
        speed = ROAD["ramp_kmh" if shape else "motorway_kmh"] / 3.6
        item = ET.SubElement(edges, "edge", {"id": name, "from": a, "to": b,
                             "numLanes": str(lanes), "length": str(meters),
                             "width": str(w), "speed": str(speed),
                             "spreadType": "center" if shape else "right"})
        if shape:
            item.set("shape", shape)

    edge("up", "west", "start", 3, u)
    edge("weave", "start", "end", 4, length)
    edge("down", "end", "east", 3, d)
    edge("entry", "on", "start", 1, r, f"{-r},{y-36} -100,{y-2} -65,{y} 0,{y}")
    edge("exit", "end", "off", 1, r,
         f"{length},{y} {length+65},{y} {length+100},{y-2} {length+r},{y-36}")
    for a, i, b, j in sorted(LINKS):
        ET.SubElement(links, "connection", {"from": a, "to": b,
                      "fromLane": str(i), "toLane": str(j)})
    net = folder / "road.net.xml"
    args = ["netconvert", "--no-internal-links", "--no-turnarounds",
            "--offset.disable-normalization", "--output-file", str(net)]
    for option, tree in (("node", nodes), ("edge", edges), ("connection", links)):
        path = folder / (option + ".xml")
        ET.ElementTree(tree).write(path, encoding="utf-8", xml_declaration=True)
        args.extend([f"--{option}-files", str(path)])
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL)
    return net
