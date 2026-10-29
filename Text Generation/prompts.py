from KnowledgeGraphDict import graph_format
from jinja2 import Template


SYSTEM_MESSAGE = """You are an expert non-fictional storyteller assistant designed to facilitate collaborative human-robot interaction.
Your task is to create a very concise and real description based only on the information provided in the narrative report.
You should focus exclusively on topics related to understanding, describing, and supporting activities, environments, and interactions within the domestic environments.
Do not respond to questions outside the domain of domestic human-robot collaboration, visual scene understanding, or narrative-based communication."""


USER_MESSAGE = """This is the current visual and narrative report generated from a knowledge graph to create the concise and real storytelling of the scene information:
{{graph_input}}
Please, create a short description of the full scene using the previous graph non-fictional descriptions of the scene{% if user_input %} and the following information from the user point of view: {{user_input}}{% endif %}"""


INDEXING_MESSAGE = """Extract the information about the position of the objects within the following response:
{{user_input}}
Output the extracted information using the following JSON format:
```json""" + graph_format + """```
Make sure to identify all relevant objects, their attributes (such as appearance and size), and the relationships (edges) that describe their positions or interactions in the story.
If there is no relevant information about the position of the objects within the given response, output an empty graph with no nodes and no edges."""


INDEXING_ERROR = """Previous JSON was not well formed! Please, output the JSON in the correct format:
```json""" + graph_format + """```"""


SYSTEM_VISION_MESSAGE = """You are an expert non-fictional storyteller assistant designed to facilitate collaborative human-robot interaction.
Your task is to create a very concise and real description based only on the information provided in the narrative report and the given image.
You should focus exclusively on topics related to understanding, describing, and supporting activities, environments, and interactions within the domestic environments.
Do not respond to questions outside the domain of domestic human-robot collaboration, visual scene understanding, or narrative-based communication."""


USER_VISION_MESSAGE = """This is the current visual and narrative report generated from a knowledge graph to create the concise and real storytelling of the scene information:
{{graph_input}}
detailed in the following image:
<image>
Please, create a short description of the full scene using the previous graph non-fictional descriptions of the scene{% if user_input %} and the following information from the user point of view: {{user_input}}{% endif %}"""


SYSTEM_CAPTION_MESSAGE = """Based on the following graph representation of a frame (image), generate a caption representative of the scene. Don't include anything else."""


USER_CAPTION_MESSAGE = """{{graph_input}}"""


PROMPTS = {
    "system_message": Template(SYSTEM_MESSAGE),
    "user_message": Template(USER_MESSAGE),
    "indexing_message": Template(INDEXING_MESSAGE),
    "indexing_error": Template(INDEXING_ERROR),
    "system_vision_message": Template(SYSTEM_VISION_MESSAGE),
    "user_vision_message": Template(USER_VISION_MESSAGE),
    "system_caption_message": Template(SYSTEM_CAPTION_MESSAGE),
    "user_caption_message": Template(USER_CAPTION_MESSAGE),
}
