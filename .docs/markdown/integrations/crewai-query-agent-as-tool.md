---
layout: recipe
toc: True
title: "Weaviate Query Agent with Crew AI"
featured: False
integration: True
agent: False
tags: ['Query Agent', 'Integration']
---
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/weaviate/recipes/blob/main/integrations/llm-agent-frameworks/crewai/crewai-query-agent-as-tool.ipynb)

## Weaviate Query Agent with Crew AI

This notebook will show you how to define the Weaviate Query Agent as a tool through the Crew AI.

## Requirements
1. Weaviate Cloud instance (WCD): The Weaviate Query Agent is only accessible through WCD at the moment. You can create a serverless cluster or a free 14-day sandbox [here](https://console.weaviate.cloud/).
2. Install Crew AI with `pip install crewai`
3. Install the Weaviate Agents package with `pip install weaviate-agents`
4. You'll need a Weaviate cluster with data. If you don't have one, check out [this notebook](https://github.com/weaviate/recipes/blob/main/integrations/Weaviate-Import-Example.ipynb) to import the Weaviate Blogs.

```python
!pip install --quiet weaviate-client weaviate-agents crewai crewai-tools ipywidgets
```

## Import libraries and keys

```python
import weaviate
from weaviate_agents.query import QueryAgent
import os

from crewai.tools import tool
from crewai import Agent
from crewai import Task
from crewai import Crew, Process
from pydantic import BaseModel, Field
from typing import Type
from crewai.tools import BaseTool

```

Python output:
```text
<frozen importlib._bootstrap>:1342: ImportWarning: Cannot set an attribute on 'crewai.rag' for child module 'embeddings'
<frozen importlib._bootstrap>:1342: ImportWarning: Cannot set an attribute on 'crewai.rag' for child module 'storage'
```
```python
#os.environ["WEAVIATE_URL"] = ""
#os.environ["WEAVIATE_API_KEY"] = ""
```

## Define Weaviate Query Agent as a tool

```python
class WeaviateQuerySchema(BaseModel):
    """Input for WeaviateQueryAgentTool."""

    query: str = Field(
        ...,
        description="The query to search retrieve relevant information from the Weaviate database. Pass only the query, not the question.",
    )

class WeaviateQueryAgentTool(BaseTool):
    name: str = Field(default="Weaviate Query Agent")
    description: str = Field(
        default="Send a query to the database and get the response."
    )
    args_schema: Type[BaseModel] = WeaviateQuerySchema

    def send_query_agent_request(self, query: str) -> str:
        """
        Send a query to the database and get the response.

        Args:
            query (str): The question or query to search for in the database. This can be any natural language question related to the content stored in the database.

        Returns:
            str: The response from the database containing relevant information.
        """

        weaviate_client = weaviate.connect_to_weaviate_cloud(
            cluster_url=os.getenv("WEAVIATE_URL"),
            auth_credentials=weaviate.auth.AuthApiKey(os.getenv("WEAVIATE_API_KEY")),
        )
        query_agent = QueryAgent(
            client=weaviate_client,
            collections=[
                "WeaviateBlogChunk" # we are using the Weaviate Embeddings for our Blogs collection
            ],
        )
        runner = query_agent.run(query)
        print("runner", runner)
        return runner.final_answer

    def _run(self, query: str) -> str:
        return self.send_query_agent_request(query)
    

query_agent_tool = WeaviateQueryAgentTool()
```

```python
researcher = Agent(
    role="Blog Content Researcher",
    goal="Find relevant blog posts and extract key information",
    backstory="You're specialized in analyzing blog content to extract insights and answers",
    verbose=True,
    tools=[query_agent_tool],
    llm='gpt-4'
)
```

```python
research_task = Task(
    description="Research blog posts about packaging software applications with Docker",
    expected_output="A summary of key information from relevant blog posts",
    agent=researcher
)
```

```python
blog_crew = Crew(
    agents=[researcher],
    tasks=[research_task],
    process=Process.sequential,
    verbose=True,
    tracing=True
)
```

## Query Time

```python
result = blog_crew.kickoff()

print(result)
```

Python output:
```text
<frozen importlib._bootstrap_external>:781: ResourceWarning: unclosed database in <sqlite3.Connection object at 0x1189e76a0>
ResourceWarning: Enable tracemalloc to get the object allocation traceback
<frozen importlib._bootstrap_external>:781: ResourceWarning: unclosed database in <sqlite3.Connection object at 0x11975ed40>
ResourceWarning: Enable tracemalloc to get the object allocation traceback
```
<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}>╭─────────────────────────────────────────────── 🤖 Agent Started ────────────────────────────────────────────────╮
│                                                                                                                 │
│  Agent: Blog Content Researcher                                                                                 │
│                                                                                                                 │
│  Task: Research blog posts about packaging software applications with Docker                                    │
│                                                                                                                 │
╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯</pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}></pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}>╭──────────────────────────────────────────── Crew Execution Started ─────────────────────────────────────────────╮
│                                                                                                                 │
│  Crew Execution Started                                                                                         │
│  Name: crew                                                                                                     │
│  ID: 5ccb9ad5-eb97-4281-b3fa-6543ba32c1f6                                                                       │
│  Tool Args:                                                                                                     │
│                                                                                                                 │
│                                                                                                                 │
╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯</pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}></pre>

    Output()

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}>/var/folders/4j/js2lp8b17zs2cvk9v9pl26cc0000gn/T/ipykernel_29783/1787021759.py:38: DeprecationWarning: 
QueryAgent.run() is deprecated and will be removed in a future release. Use QueryAgent.ask() instead.
  runner = query_agent.run(query)</pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}>runner output_type='final_state' original_query='Docker packaging software applications blog posts' 
collection_names=['WeaviateBlogChunk'] searches=[[QueryResultWithCollection(queries=['Docker packaging software 
applications'], filters=[[]], filter_operators='AND', collection='WeaviateBlogChunk')]] aggregations=[] 
usage=Usage(requests=4, request_tokens=253, response_tokens=25, total_tokens=278, details=None) 
total_time=12.615102767944336 is_partial_answer=False missing_information=[] final_answer="There are several 
insightful blog posts and tutorials related to packaging software applications using Docker, especially in the 
context of deploying and running Weaviate, a vector search engine, and related applications:\n\n1. **Getting 
Started with Weaviate via Docker**: You can start development quickly by running a simple Docker command or using a
`docker-compose.yml` file to customize your instance. Weaviate's Docker images are available and come with 
improvements such as faster imports, updates, and deletions, which enhance upload times for frequent changes. Some 
posts highlight simplified Docker configurations where Weaviate runs without need for complex setup.\n\n2. 
**Enabling Modules in Docker Compose**: When deploying Weaviate locally with Docker, you often enable specific 
modules like `text2vec-openai`, `generative-openai`, or `sum-transformers` by specifying environment variables in 
`docker-compose.yml`. This allows rich features such as vectorization and generation using OpenAI or other models. 
API keys like OpenAI's can be passed either in environment variables or during runtime.\n\n3. **Building Full-Stack
Applications Using Docker**: Tutorials guide you through building full-stack apps, for example, an image search app
with Python, Flask, and Weaviate. These tutorials assume familiarity with spinning up Weaviate instances via Docker
and vector search concepts, showcasing how Docker streamlines local development and deployment.\n\n4. **Using 
Docker with AI Agents like Auto-GPT**: Docker helps package and run complex AI agents, such as Auto-GPT, ensuring 
the containers can communicate (e.g., with Weaviate). These approaches include Docker or virtual environments, with
`.env` files for configuration. Docker commands to build and run such containers link them to memory backends like 
Weaviate.\n\n5. **Backups and Persistence Using Docker Volumes**: Docker Compose files are tailored to include 
volumes and environment variables that enable local backups and persistence for Weaviate data, thereby enhancing 
reliability and data safety in containerized environments.\n\n6. **Multimodal Search Applications with Docker**: 
Some blog posts explain building advanced search systems supporting multiple data types (text, image, audio, video)
using Docker for local deployment. These posts provide example `docker-compose.yml` setups for multimodal models 
and demonstrate how to import and manage media within Dockerized Weaviate instances.\n\n7. **Plugin and Web App 
Development with Docker**: Guides include steps for plugin development, starting from building web apps locally 
with Docker-based dev containers and ending with deployment on platforms like Fly.io.\n\nIn summary, Docker 
packaging for software applications, especially for AI and search-focused software like Weaviate, involves crafting
`docker-compose.yml` for enabling modules, setting environment variables, managing data volumes, and running 
containerized services locally or remotely. Blog posts often offer example files, commands, and step-by-step 
tutorials to bootstrap development swiftly, configure AI module integrations, handle backups, and extend 
applications with plugins or multimodal capabilities — all facilitated by Docker's containerization technology." 
sources=[Source(object_id='f86632c8-2456-49dd-a36e-444e8e6bebfb', collection='WeaviateBlogChunk'), 
Source(object_id='c546c0c6-4a61-4f86-a685-8da3f4c358eb', collection='WeaviateBlogChunk'), 
Source(object_id='93c70aa0-fcec-4028-9307-5619245ec43a', collection='WeaviateBlogChunk'), 
Source(object_id='5b7c96c4-168d-40af-9400-9557e0d861b1', collection='WeaviateBlogChunk'), 
Source(object_id='3393fe13-8821-4268-a72a-dbe946020b15', collection='WeaviateBlogChunk'), 
Source(object_id='c1706196-ae19-4640-9846-0b05f9048f31', collection='WeaviateBlogChunk'), 
Source(object_id='48165a96-72b9-4025-a05f-23f07643c8be', collection='WeaviateBlogChunk'), 
Source(object_id='7c0abdd0-b670-4283-b5bf-702415db5548', collection='WeaviateBlogChunk'), 
Source(object_id='a7320ad1-9f3a-4b0b-8288-b93bd5843de5', collection='WeaviateBlogChunk'), 
Source(object_id='f95781c5-be11-435f-95e7-fd4bccf2f5de', collection='WeaviateBlogChunk'), 
Source(object_id='b1492688-e5f4-41db-bc4b-ed0be35a67c0', collection='WeaviateBlogChunk')]</pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}>/Users/dudanogueira/dev/weaviate/recipes/integrations/llm-agent-frameworks/crewai/.venv/lib/python3.13/site-package
s/weaviate/warnings.py:302: ResourceWarning: Con004: The connection to Weaviate was not closed properly. This can 
lead to memory leaks.
            Please make sure to close the connection using `client.close()`.
  warnings.warn(</pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}>/var/folders/4j/js2lp8b17zs2cvk9v9pl26cc0000gn/T/ipykernel_29783/1787021759.py:43: ResourceWarning: unclosed 
&lt;ssl.SSLSocket fd=103, family=2, type=1, proto=0, laddr=('192.168.28.139', 63404), raddr=('34.36.172.118', 443)&gt;
  return self.send_query_agent_request(query)
ResourceWarning: Enable tracemalloc to get the object allocation traceback</pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}></pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}>╭──────────────────────────────────────────── 🔧 Agent Tool Execution ────────────────────────────────────────────╮
│                                                                                                                 │
│  Agent: Blog Content Researcher                                                                                 │
│                                                                                                                 │
│  Thought: In order to provide a summary of the key information from relevant blog posts about packaging         │
│  software applications with Docker, I'll need to use the Weaviate Query Agent to search for and collect this    │
│  content.                                                                                                       │
│                                                                                                                 │
│  Using Tool: Weaviate Query Agent                                                                               │
│                                                                                                                 │
╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯</pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}></pre>

    Output()

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}></pre>

    There are several insightful blog posts and tutorials related to packaging software applications using Docker, especially in the context of deploying and running Weaviate, a vector search engine, and related applications:
    
    1. **Getting Started with Weaviate via Docker**: You can start development quickly by running a simple Docker command or using a `docker-compose.yml` file to customize your instance. Weaviate's Docker images are available and come with improvements such as faster imports, updates, and deletions, which enhance upload times for frequent changes. Some posts highlight simplified Docker configurations where Weaviate runs without need for complex setup.
    
    2. **Enabling Modules in Docker Compose**: When deploying Weaviate locally with Docker, you often enable specific modules like `text2vec-openai`, `generative-openai`, or `sum-transformers` by specifying environment variables in `docker-compose.yml`. This allows rich features such as vectorization and generation using OpenAI or other models. API keys like OpenAI's can be passed either in environment variables or during runtime.
    
    3. **Building Full-Stack Applications Using Docker**: Tutorials guide you through building full-stack apps, for example, an image search app with Python, Flask, and Weaviate. These tutorials assume familiarity with spinning up Weaviate instances via Docker and vector search concepts, showcasing how Docker streamlines local development and deployment.
    
    4. **Using Docker with AI Agents like Auto-GPT**: Docker helps package and run complex AI agents, such as Auto-GPT, ensuring the containers can communicate (e.g., with Weaviate). These approaches include Docker or virtual environments, with `.env` files for configuration. Docker commands to build and run such containers link them to memory backends like Weaviate.
    
    5. **Backups and Persistence Using Docker Volumes**: Docker Compose files are tailored to include volumes and environment variables that enable local backups and persistence for Weaviate data, thereby enhancing reliability and data safety in containerized environments.
    
    6. **Multimodal Search Applications with Docker**: Some blog posts explain building advanced search systems supporting multiple data types (text, image, audio, video) using Docker for local deployment. These posts provide example `docker-compose.yml` setups for multimodal models and demonstrate how to import and manage media within Dockerized Weaviate instances.
    
    7. **Plugin and Web App Development with Docker**: Guides include steps for plugin development, starting from building web apps locally with Docker-based dev containers and ending with deployment on platforms like Fly.io.
    
    In summary, Docker packaging for software applications, especially for AI and search-focused software like Weaviate, involves crafting `docker-compose.yml` for enabling modules, setting environment variables, managing data volumes, and running containerized services locally or remotely. Blog posts often offer example files, commands, and step-by-step tutorials to bootstrap development swiftly, configure AI module integrations, handle backups, and extend applications with plugins or multimodal capabilities — all facilitated by Docker's containerization technology.

    /Users/dudanogueira/dev/weaviate/recipes/integrations/llm-agent-frameworks/crewai/.venv/lib/python3.13/site-packages/rich/text.py:748: ResourceWarning: unclosed database in <sqlite3.Connection object at 0x11975ed40>
      spans.sort(key=itemgetter(0, 1))
    ResourceWarning: Enable tracemalloc to get the object allocation traceback

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}>╭───────────────────────────────────────────── ✅ Agent Final Answer ─────────────────────────────────────────────╮
│                                                                                                                 │
│  Agent: Blog Content Researcher                                                                                 │
│                                                                                                                 │
│  Final Answer:                                                                                                  │
│  There are several insightful blog posts and tutorials related to packaging software applications using         │
│  Docker, especially in the context of deploying and running Weaviate, a vector search engine, and related       │
│  applications:                                                                                                  │
│                                                                                                                 │
│  1. **Getting Started with Weaviate via Docker**: You can start development quickly by running a simple Docker  │
│  command or using a `docker-compose.yml` file to customize your instance. Weaviate's Docker images are          │
│  available and come with improvements such as faster imports, updates, and deletions, which enhance upload      │
│  times for frequent changes. Some posts highlight simplified Docker configurations where Weaviate runs without  │
│  need for complex setup.                                                                                        │
│                                                                                                                 │
│  2. **Enabling Modules in Docker Compose**: When deploying Weaviate locally with Docker, you often enable       │
│  specific modules like `text2vec-openai`, `generative-openai`, or `sum-transformers` by specifying environment  │
│  variables in `docker-compose.yml`. This allows rich features such as vectorization and generation using        │
│  OpenAI or other models. API keys like OpenAI's can be passed either in environment variables or during         │
│  runtime.                                                                                                       │
│                                                                                                                 │
│  3. **Building Full-Stack Applications Using Docker**: Tutorials guide you through building full-stack apps,    │
│  for example, an image search app with Python, Flask, and Weaviate. These tutorials assume familiarity with     │
│  spinning up Weaviate instances via Docker and vector search concepts, showcasing how Docker streamlines local  │
│  development and deployment.                                                                                    │
│                                                                                                                 │
│  4. **Using Docker with AI Agents like Auto-GPT**: Docker helps package and run complex AI agents, such as      │
│  Auto-GPT, ensuring the containers can communicate (e.g., with Weaviate). These approaches include Docker or    │
│  virtual environments, with `.env` files for configuration. Docker commands to build and run such containers    │
│  link them to memory backends like Weaviate.                                                                    │
│                                                                                                                 │
│  5. **Backups and Persistence Using Docker Volumes**: Docker Compose files are tailored to include volumes and  │
│  environment variables that enable local backups and persistence for Weaviate data, thereby enhancing           │
│  reliability and data safety in containerized environments.                                                     │
│                                                                                                                 │
│  6. **Multimodal Search Applications with Docker**: Some blog posts explain building advanced search systems    │
│  supporting multiple data types (text, image, audio, video) using Docker for local deployment. These posts      │
│  provide example `docker-compose.yml` setups for multimodal models and demonstrate how to import and manage     │
│  media within Dockerized Weaviate instances.                                                                    │
│                                                                                                                 │
│  7. **Plugin and Web App Development with Docker**: Guides include steps for plugin development, starting from  │
│  building web apps locally with Docker-based dev containers and ending with deployment on platforms like        │
│  Fly.io.                                                                                                        │
│                                                                                                                 │
│  In summary, Docker packaging for software applications, especially for AI and search-focused software like     │
│  Weaviate, involves crafting `docker-compose.yml` for enabling modules, setting environment variables,          │
│  managing data volumes, and running containerized services locally or remotely. Blog posts often offer example  │
│  files, commands, and step-by-step tutorials to bootstrap development swiftly, configure AI module              │
│  integrations, handle backups, and extend applications with plugins or multimodal capabilities — all            │
│  facilitated by Docker's containerization technology.                                                           │
│                                                                                                                 │
╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯</pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}>╭──────────────────────────────────────────────── Task Completion ────────────────────────────────────────────────╮
│                                                                                                                 │
│  Task Completed                                                                                                 │
│  Name: e09d9c02-ee99-481f-8e54-f175a375fe5e                                                                     │
│  Agent: Blog Content Researcher                                                                                 │
│  Tool Args:                                                                                                     │
│                                                                                                                 │
│                                                                                                                 │
╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯</pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}>╭──────────────────────────────────────────────── Crew Completion ────────────────────────────────────────────────╮
│                                                                                                                 │
│  Crew Execution Completed                                                                                       │
│  Name: crew                                                                                                     │
│  ID: 5ccb9ad5-eb97-4281-b3fa-6543ba32c1f6                                                                       │
│  Tool Args:                                                                                                     │
│  Final Output: There are several insightful blog posts and tutorials related to packaging software              │
│  applications using Docker, especially in the context of deploying and running Weaviate, a vector search        │
│  engine, and related applications:                                                                              │
│                                                                                                                 │
│  1. **Getting Started with Weaviate via Docker**: You can start development quickly by running a simple Docker  │
│  command or using a `docker-compose.yml` file to customize your instance. Weaviate's Docker images are          │
│  available and come with improvements such as faster imports, updates, and deletions, which enhance upload      │
│  times for frequent changes. Some posts highlight simplified Docker configurations where Weaviate runs without  │
│  need for complex setup.                                                                                        │
│                                                                                                                 │
│  2. **Enabling Modules in Docker Compose**: When deploying Weaviate locally with Docker, you often enable       │
│  specific modules like `text2vec-openai`, `generative-openai`, or `sum-transformers` by specifying environment  │
│  variables in `docker-compose.yml`. This allows rich features such as vectorization and generation using        │
│  OpenAI or other models. API keys like OpenAI's can be passed either in environment variables or during         │
│  runtime.                                                                                                       │
│                                                                                                                 │
│  3. **Building Full-Stack Applications Using Docker**: Tutorials guide you through building full-stack apps,    │
│  for example, an image search app with Python, Flask, and Weaviate. These tutorials assume familiarity with     │
│  spinning up Weaviate instances via Docker and vector search concepts, showcasing how Docker streamlines local  │
│  development and deployment.                                                                                    │
│                                                                                                                 │
│  4. **Using Docker with AI Agents like Auto-GPT**: Docker helps package and run complex AI agents, such as      │
│  Auto-GPT, ensuring the containers can communicate (e.g., with Weaviate). These approaches include Docker or    │
│  virtual environments, with `.env` files for configuration. Docker commands to build and run such containers    │
│  link them to memory backends like Weaviate.                                                                    │
│                                                                                                                 │
│  5. **Backups and Persistence Using Docker Volumes**: Docker Compose files are tailored to include volumes and  │
│  environment variables that enable local backups and persistence for Weaviate data, thereby enhancing           │
│  reliability and data safety in containerized environments.                                                     │
│                                                                                                                 │
│  6. **Multimodal Search Applications with Docker**: Some blog posts explain building advanced search systems    │
│  supporting multiple data types (text, image, audio, video) using Docker for local deployment. These posts      │
│  provide example `docker-compose.yml` setups for multimodal models and demonstrate how to import and manage     │
│  media within Dockerized Weaviate instances.                                                                    │
│                                                                                                                 │
│  7. **Plugin and Web App Development with Docker**: Guides include steps for plugin development, starting from  │
│  building web apps locally with Docker-based dev containers and ending with deployment on platforms like        │
│  Fly.io.                                                                                                        │
│                                                                                                                 │
│  In summary, Docker packaging for software applications, especially for AI and search-focused software like     │
│  Weaviate, involves crafting `docker-compose.yml` for enabling modules, setting environment variables,          │
│  managing data volumes, and running containerized services locally or remotely. Blog posts often offer example  │
│  files, commands, and step-by-step tutorials to bootstrap development swiftly, configure AI module              │
│  integrations, handle backups, and extend applications with plugins or multimodal capabilities — all            │
│  facilitated by Docker's containerization technology.                                                           │
│                                                                                                                 │
│                                                                                                                 │
╰─────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯</pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}></pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}></pre>

<pre style={{whiteSpace: 'pre', overflowX: 'auto', lineHeight: 'normal', fontFamily: 'Menlo,\'DejaVu Sans Mono\',consolas,\'Courier New\',monospace'}}></pre>

    [32m╭─[0m[32m─────────────────────────[0m[32m Trace Batch Finalization [0m[32m─────────────────────────[0m[32m─╮[0m
    [32m│[0m ✅ Trace batch finalized with session ID:                                    [32m│[0m
    [32m│[0m bd19de78-b2ec-4f10-bbf7-d0d86b0f5f01                                         [32m│[0m
    [32m│[0m                                                                              [32m│[0m
    [32m│[0m 🔗 View here:                                                                [32m│[0m
    [32m│[0m https://app.crewai.com/crewai_plus/ephemeral_trace_batches/bd19de78-b2ec-4f1 [32m│[0m
    [32m│[0m 0-bbf7-d0d86b0f5f01?access_code=TRACE-2f63187f43                             [32m│[0m
    [32m│[0m 🔑 Access Code: TRACE-2f63187f43                                             [32m│[0m
    [32m╰──────────────────────────────────────────────────────────────────────────────╯[0m