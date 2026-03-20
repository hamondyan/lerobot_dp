# AGENTS

<skills_system priority="1">

## Available Skills

<!-- SKILLS_TABLE_START -->
<usage>
When users ask you to perform tasks, check if any of the available skills below can help complete the task more effectively. Skills provide specialized capabilities and domain knowledge.

How to use skills:
- Invoke: `npx openskills read <skill-name>` (run in your shell)
  - For multiple: `npx openskills read skill-one,skill-two`
- The skill content will load with detailed instructions on how to complete the task
- Base directory provided in output for resolving bundled resources (references/, scripts/, assets/)

Usage notes:
- Only use skills listed in <available_skills> below
- Do not invoke a skill that is already loaded in your context
- Each skill invocation is stateless
</usage>

<available_skills>

<skill>
<name>skill-creator</name>
<description>Create new skills, modify and improve existing skills, and measure skill performance. Use when users want to create a skill from scratch, edit, or optimize an existing skill, run evals to test a skill, benchmark skill performance with variance analysis, or optimize a skill's description for better triggering accuracy.</description>
<location>project</location>
</skill>

<skill>
<name>project-map</name>
<description>Bootstrap lightweight onboarding docs for an unfamiliar repository. Use this whenever the user opens, clones, or downloads a repo for the first time, wants a quick codebase map, asks to add or update root AGENTS.md or README.md plus a few high-value directory docs, or wants to improve later AI-assisted coding efficiency, token usage, and accuracy. Also use this skill for prompts like "梳理仓库", "项目地图", "第一次打开项目", "补 AGENTS.md", "给重要目录写说明文档", or "先别改功能，先把这个项目讲清楚".</description>
<location>project</location>
</skill>

<skill>
<name>python-env-integration</name>
<description>Analyze, plan, implement, and verify a shared Python environment across two or more repositories. Use this whenever the user wants to merge conda or venv environments, compare `pyproject.toml` with `requirements.txt`, build one environment for multiple repos, resolve Python or Torch or CUDA or NumPy conflicts, find hidden runtime dependencies, patch small compatibility issues in third-party code, or design smoke tests and rollout plans for a new unified environment. Also use for prompts like "整合虚拟环境", "统一 conda 环境", "合并 requirements", "做一个共享环境", "环境迁移计划", "新建一个同时支持两个项目的新环境", or "can these repos share one env".</description>
<location>project</location>
</skill>

</available_skills>
<!-- SKILLS_TABLE_END -->

</skills_system>

## Rules

- Before executing shell commands from this repository that may be affected by the Python environment, first activate the `lerobot_cut3r` virtual environment with `source /remote-home/share/chenglong/conda/bin/activate /remote-home/share/chenglong/conda/envs/lerobot_cut3r`.
- If a command is run in a fresh shell session, activate the correct environment again before continuing.
- Before making substantial edits inside a subdirectory that has a local `README.md` or `AGENTS.md`, read that local guide first.
