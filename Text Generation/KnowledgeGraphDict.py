graph_format = """
{
  "nodes": [
    { "id": "string", "label": "string",
      "attributes": { "key": "string", ... },
      "location": "x1,y1,x2,y2,confidence" }
  ],
  "edges": [
    { "source": "nodeId", "predicate": "string", "target": "nodeId" }
  ]
}
"""


class NodeDict(dict):
    predicate: str
    source: str
    target: str


class EdgeAttributesDict(dict):
    appearance: str
    size: str


class EdgeDict(dict):
    attributes: EdgeAttributesDict
    id: str
    label: str
    location: str


class GraphDict(dict):
    nodes: list[NodeDict]
    edges: list[EdgeDict]

