"""
Personal Dev Agent - Core ReAct Loop
Uses Anthropic tool use to autonomously complete dev tasks.
"""

import json
import os
import subprocess
import anthropic
import urllib.request
import urllib.error
import urllib.parse
import base64
from pathlib import Path
from datetime import datetime

# Load .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed, fall back to shell environment

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN")

def github_request(path: str, method: str = "GET", body: dict = None) -> dict:
    """Make an authenticated GitHub API request."""
    if not GITHUB_TOKEN:
        raise ValueError("GITHUB_TOKEN environment variable not set.")
    url = f"https://api.github.com{path}"
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json",
    }
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        error_body = e.read().decode()
        raise RuntimeError(f"GitHub API error {e.code}: {error_body}")

SYSTEM_PROMPT = """You are a Personal Dev Agent — an autonomous assistant that helps developers complete coding tasks.

You have access to the following tools:

Filesystem:
- read_file: Read the contents of a file
- write_file: Write content to a file
- list_directory: List files in a directory
- run_command: Run a shell command (safe commands only)
- search_files: Search for a pattern in files

GitHub:
- github_get_repo: Get metadata about a repo
- github_list_files: List files/directories in a repo at a given path
- github_read_file: Read a file's contents from a GitHub repo
- github_search_code: Search for code across GitHub repos
- github_list_issues: List issues in a repo
- github_create_issue: Create a new issue in a repo
- github_get_issue: Get details of a specific issue
- github_list_prs: List pull requests in a repo
- github_get_pr: Get a PR's details and diff

Work through tasks step by step. Think before each action. When you're done, summarize what you did.
For GitHub tasks, always use owner/repo format (e.g. 'octocat/hello-world').
Always be explicit about what you're doing and why. If you encounter an error, explain it and try an alternative approach.
"""

# --- Tool Definitions ---
TOOLS = [
    {
        "name": "read_file",
        "description": "Read the contents of a file at the given path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative or absolute file path"}
            },
            "required": ["path"]
        }
    },
    {
        "name": "write_file",
        "description": "Write content to a file. Creates the file if it doesn't exist.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path to write to"},
                "content": {"type": "string", "description": "Content to write"}
            },
            "required": ["path", "content"]
        }
    },
    {
        "name": "list_directory",
        "description": "List files and directories at the given path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path to list", "default": "."}
            },
            "required": []
        }
    },
    {
        "name": "run_command",
        "description": "Run a shell command. Use for safe commands like git status, npm test, python script.py, etc.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run"},
                "cwd": {"type": "string", "description": "Working directory (optional)"}
            },
            "required": ["command"]
        }
    },
    {
        "name": "search_files",
        "description": "Search for a string pattern across files in a directory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "String to search for"},
                "directory": {"type": "string", "description": "Directory to search in", "default": "."},
                "file_extension": {"type": "string", "description": "Filter by extension e.g. '.py'"}
            },
            "required": ["pattern"]
        }
    },

    # --- GitHub Tools ---
    {
        "name": "github_get_repo",
        "description": "Get metadata about a GitHub repository (description, stars, language, topics, etc.)",
        "input_schema": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "Repository in owner/repo format, e.g. 'octocat/hello-world'"}
            },
            "required": ["repo"]
        }
    },
    {
        "name": "github_list_files",
        "description": "List files and directories in a GitHub repository at a given path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "Repository in owner/repo format"},
                "path": {"type": "string", "description": "Path within the repo (default: root)", "default": ""},
                "branch": {"type": "string", "description": "Branch name (default: default branch)"}
            },
            "required": ["repo"]
        }
    },
    {
        "name": "github_read_file",
        "description": "Read the contents of a file from a GitHub repository.",
        "input_schema": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "Repository in owner/repo format"},
                "path": {"type": "string", "description": "File path within the repo"},
                "branch": {"type": "string", "description": "Branch name (default: default branch)"}
            },
            "required": ["repo", "path"]
        }
    },
    {
        "name": "github_search_code",
        "description": "Search for code across GitHub repositories.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query, e.g. 'useState repo:facebook/react'"},
                "per_page": {"type": "integer", "description": "Results per page (default 10, max 30)"}
            },
            "required": ["query"]
        }
    },
    {
        "name": "github_list_issues",
        "description": "List issues in a GitHub repository.",
        "input_schema": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "Repository in owner/repo format"},
                "state": {"type": "string", "description": "Issue state: 'open', 'closed', or 'all' (default: 'open')"},
                "labels": {"type": "string", "description": "Comma-separated label names to filter by"},
                "per_page": {"type": "integer", "description": "Number of issues to return (default 10, max 30)"}
            },
            "required": ["repo"]
        }
    },
    {
        "name": "github_create_issue",
        "description": "Create a new issue in a GitHub repository.",
        "input_schema": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "Repository in owner/repo format"},
                "title": {"type": "string", "description": "Issue title"},
                "body": {"type": "string", "description": "Issue body (markdown supported)"},
                "labels": {"type": "array", "items": {"type": "string"}, "description": "Labels to apply"}
            },
            "required": ["repo", "title"]
        }
    },
    {
        "name": "github_get_issue",
        "description": "Get details of a specific GitHub issue including its comments.",
        "input_schema": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "Repository in owner/repo format"},
                "issue_number": {"type": "integer", "description": "Issue number"}
            },
            "required": ["repo", "issue_number"]
        }
    },
    {
        "name": "github_list_prs",
        "description": "List pull requests in a GitHub repository.",
        "input_schema": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "Repository in owner/repo format"},
                "state": {"type": "string", "description": "'open', 'closed', or 'all' (default: 'open')"},
                "per_page": {"type": "integer", "description": "Number of PRs to return (default 10)"}
            },
            "required": ["repo"]
        }
    },
    {
        "name": "github_get_pr",
        "description": "Get details of a specific pull request including changed files and diff.",
        "input_schema": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "Repository in owner/repo format"},
                "pr_number": {"type": "integer", "description": "Pull request number"},
                "include_diff": {"type": "boolean", "description": "Whether to include the full diff (default: false)"}
            },
            "required": ["repo", "pr_number"]
        }
    }
]

# --- Tool Executor ---
def execute_tool(tool_name: str, tool_input: dict) -> str:
    try:
        if tool_name == "read_file":
            path = Path(tool_input["path"])
            if not path.exists():
                return f"Error: File '{path}' not found."
            return path.read_text()

        elif tool_name == "write_file":
            path = Path(tool_input["path"])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(tool_input["content"])
            return f"Successfully wrote {len(tool_input['content'])} characters to '{path}'."

        elif tool_name == "list_directory":
            dir_path = Path(tool_input.get("path", "."))
            if not dir_path.exists():
                return f"Error: Directory '{dir_path}' not found."
            entries = []
            for entry in sorted(dir_path.iterdir()):
                kind = "📁" if entry.is_dir() else "📄"
                entries.append(f"{kind} {entry.name}")
            return "\n".join(entries) if entries else "(empty directory)"

        elif tool_name == "run_command":
            # Safety check — block destructive commands
            command = tool_input["command"]
            blocked = ["rm -rf", "sudo", "chmod 777", "mkfs", "dd if="]
            for b in blocked:
                if b in command:
                    return f"Error: Command blocked for safety: '{b}'"
            cwd = tool_input.get("cwd", None)
            result = subprocess.run(
                command, shell=True, capture_output=True, text=True,
                timeout=30, cwd=cwd
            )
            output = result.stdout + result.stderr
            return output.strip() or "(no output)"

        elif tool_name == "search_files":
            pattern = tool_input["pattern"]
            directory = Path(tool_input.get("directory", "."))
            ext = tool_input.get("file_extension", None)
            matches = []
            glob = f"**/*{ext}" if ext else "**/*"
            for file in directory.glob(glob):
                if file.is_file():
                    try:
                        text = file.read_text(errors="ignore")
                        for i, line in enumerate(text.splitlines(), 1):
                            if pattern.lower() in line.lower():
                                matches.append(f"{file}:{i}: {line.strip()}")
                    except Exception:
                        pass
            return "\n".join(matches[:50]) if matches else f"No matches found for '{pattern}'."

        elif tool_name == "github_get_repo":
            data = github_request(f"/repos/{tool_input['repo']}")
            return json.dumps({
                "name": data.get("full_name"),
                "description": data.get("description"),
                "language": data.get("language"),
                "stars": data.get("stargazers_count"),
                "forks": data.get("forks_count"),
                "open_issues": data.get("open_issues_count"),
                "default_branch": data.get("default_branch"),
                "topics": data.get("topics", []),
                "url": data.get("html_url"),
            }, indent=2)

        elif tool_name == "github_list_files":
            repo = tool_input["repo"]
            path = tool_input.get("path", "")
            branch = tool_input.get("branch", "")
            url = f"/repos/{repo}/contents/{path}"
            if branch:
                url += f"?ref={branch}"
            data = github_request(url)
            entries = []
            for item in data if isinstance(data, list) else [data]:
                icon = "📁" if item.get("type") == "dir" else "📄"
                entries.append(f"{icon} {item['name']} ({item.get('type', '?')})")
            return "\n".join(entries) if entries else "(empty)"

        elif tool_name == "github_read_file":
            repo = tool_input["repo"]
            path = tool_input["path"]
            branch = tool_input.get("branch", "")
            url = f"/repos/{repo}/contents/{path}"
            if branch:
                url += f"?ref={branch}"
            data = github_request(url)
            if data.get("encoding") == "base64":
                return base64.b64decode(data["content"]).decode("utf-8", errors="replace")
            return data.get("content", "(no content)")

        elif tool_name == "github_search_code":
            query = tool_input["query"]
            per_page = min(tool_input.get("per_page", 10), 30)
            data = github_request(f"/search/code?q={urllib.parse.quote(query)}&per_page={per_page}")
            results = []
            for item in data.get("items", []):
                results.append(f"📄 {item['repository']['full_name']} → {item['path']}\n   {item.get('html_url', '')}")
            return f"Found {data.get('total_count', 0)} results:\n\n" + "\n\n".join(results) if results else "No results found."

        elif tool_name == "github_list_issues":
            repo = tool_input["repo"]
            state = tool_input.get("state", "open")
            labels = tool_input.get("labels", "")
            per_page = min(tool_input.get("per_page", 10), 30)
            url = f"/repos/{repo}/issues?state={state}&per_page={per_page}"
            if labels:
                url += f"&labels={labels}"
            data = github_request(url)
            issues = []
            for issue in data:
                label_names = ", ".join(l["name"] for l in issue.get("labels", []))
                issues.append(f"#{issue['number']} [{issue['state']}] {issue['title']}\n   Labels: {label_names or 'none'} | Comments: {issue['comments']}\n   {issue['html_url']}")
            return "\n\n".join(issues) if issues else f"No {state} issues found."

        elif tool_name == "github_create_issue":
            repo = tool_input["repo"]
            body = {"title": tool_input["title"]}
            if "body" in tool_input:
                body["body"] = tool_input["body"]
            if "labels" in tool_input:
                body["labels"] = tool_input["labels"]
            data = github_request(f"/repos/{repo}/issues", method="POST", body=body)
            return f"✅ Issue created: #{data['number']} — {data['title']}\n{data['html_url']}"

        elif tool_name == "github_get_issue":
            repo = tool_input["repo"]
            num = tool_input["issue_number"]
            issue = github_request(f"/repos/{repo}/issues/{num}")
            comments_data = github_request(f"/repos/{repo}/issues/{num}/comments")
            comments = "\n\n".join(
                f"@{c['user']['login']}: {c['body']}" for c in comments_data
            ) or "(no comments)"
            return (
                f"#{issue['number']} {issue['title']} [{issue['state']}]\n"
                f"By: @{issue['user']['login']}\n"
                f"Labels: {', '.join(l['name'] for l in issue.get('labels', [])) or 'none'}\n\n"
                f"--- Body ---\n{issue.get('body', '(no body)')}\n\n"
                f"--- Comments ({issue['comments']}) ---\n{comments}"
            )

        elif tool_name == "github_list_prs":
            repo = tool_input["repo"]
            state = tool_input.get("state", "open")
            per_page = min(tool_input.get("per_page", 10), 30)
            data = github_request(f"/repos/{repo}/pulls?state={state}&per_page={per_page}")
            prs = []
            for pr in data:
                prs.append(
                    f"#{pr['number']} [{pr['state']}] {pr['title']}\n"
                    f"   By: @{pr['user']['login']} | {pr['head']['label']} → {pr['base']['label']}\n"
                    f"   {pr['html_url']}"
                )
            return "\n\n".join(prs) if prs else f"No {state} pull requests found."

        elif tool_name == "github_get_pr":
            repo = tool_input["repo"]
            num = tool_input["pr_number"]
            include_diff = tool_input.get("include_diff", False)
            pr = github_request(f"/repos/{repo}/pulls/{num}")
            files = github_request(f"/repos/{repo}/pulls/{num}/files")
            file_list = "\n".join(
                f"  {f['status']:>10} +{f['additions']}/-{f['deletions']} {f['filename']}"
                for f in files
            )
            result = (
                f"#{pr['number']} {pr['title']} [{pr['state']}]\n"
                f"By: @{pr['user']['login']} | {pr['head']['label']} → {pr['base']['label']}\n"
                f"Commits: {pr['commits']} | +{pr['additions']}/-{pr['deletions']} lines\n\n"
                f"--- Description ---\n{pr.get('body', '(none)')}\n\n"
                f"--- Changed Files ({pr['changed_files']}) ---\n{file_list}"
            )
            if include_diff:
                # Fetch raw diff via separate request
                diff_url = pr.get("diff_url", "")
                if diff_url:
                    try:
                        req = urllib.request.Request(diff_url, headers={"Authorization": f"Bearer {GITHUB_TOKEN}"})
                        with urllib.request.urlopen(req) as resp:
                            diff = resp.read().decode("utf-8", errors="replace")
                        result += f"\n\n--- Diff (truncated to 3000 chars) ---\n{diff[:3000]}"
                    except Exception as e:
                        result += f"\n\n(Could not fetch diff: {e})"
            return result

        else:
            return f"Unknown tool: {tool_name}"

    except Exception as e:
        return f"Tool error: {str(e)}"


# --- ReAct Agent Loop ---
def run_agent(task: str, on_event=None):
    """
    Run the agent loop for a given task.
    Yields events: {"type": "thinking"|"tool_call"|"tool_result"|"done", ...}
    on_event: optional callback for streaming events
    """
    from observability import RunTracker
    tracker = RunTracker(task).start()

    messages = [{"role": "user", "content": task}]
    events = []

    def emit(event):
        events.append(event)
        tracker.log_event(event)
        if on_event:
            on_event(event)

    max_iterations = 10
    iteration = 0

    while iteration < max_iterations:
        iteration += 1

        response = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=messages
        )

        # Extract text thinking blocks
        for block in response.content:
            if block.type == "text" and block.text.strip():
                emit({"type": "thinking", "text": block.text, "iteration": iteration})

        # Check stop reason
        if response.stop_reason == "end_turn":
            final_text = next(
                (b.text for b in response.content if b.type == "text"), 
                "Task complete."
            )
            emit({"type": "done", "text": final_text})
            break

        if response.stop_reason != "tool_use":
            emit({"type": "done", "text": "Agent stopped unexpectedly."})
            break

        # Process tool calls
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                emit({
                    "type": "tool_call",
                    "tool": block.name,
                    "input": block.input,
                    "iteration": iteration
                })

                result = execute_tool(block.name, block.input)

                emit({
                    "type": "tool_result",
                    "tool": block.name,
                    "result": result,
                    "iteration": iteration
                })

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result
                })

        # Append assistant + tool results to message history
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})

    else:
        emit({"type": "done", "text": "Max iterations reached."})

    tracker.finish()
    return events