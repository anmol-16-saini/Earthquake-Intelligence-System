# 🚀 GitHub & Docker Deployment Guide
## Earthquake Intelligence System

---

# PART 1 — PUSH TO GITHUB

---

## Prerequisites

Install **Git**: https://git-scm.com/downloads
Verify installation:
```bash
git --version
```

Create a free **GitHub account**: https://github.com

---

## Step 1 — Your Final Project Structure

Make sure your project folder looks like this before starting:

```
earthquake_app/          ← your project folder
├── app.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

Download the `Dockerfile`, `.dockerignore`, `.gitignore`, and `README.md`
files provided alongside this guide and place them in your folder.

> Note: `venv/` and `earthquake_model.pkl` are excluded by `.gitignore`
> — they should NOT be pushed to GitHub.

---

## Step 2 — Configure Git (One-Time Setup)

Open your VS Code terminal and run:

```bash
git config --global user.name "Your Name"
git config --global user.email "your@email.com"
```

Use the same email you signed up to GitHub with.

---

## Step 3 — Initialize a Local Git Repository

In the VS Code terminal, make sure you are inside your project folder:

```bash
cd "C:\Users\asain\OneDrive\Desktop\New folder\kaggle datasets\files"
```

Then initialize Git:

```bash
git init
git add .
git commit -m "Initial commit: Earthquake Intelligence System"
```

You should see something like:
```
[master (root-commit) abc1234] Initial commit: Earthquake Intelligence System
 6 files changed, ...
```

---

## Step 4 — Create a New Repository on GitHub

1. Go to https://github.com/new
2. Fill in:
   - **Repository name**: `earthquake-intelligence-system`
   - **Description**: `ML-powered seismic prediction app built with Streamlit`
   - **Visibility**: Public (or Private — your choice)
   - ❌ Do NOT check "Add a README file" (you already have one)
3. Click **"Create repository"**

GitHub will show you a page with setup commands. Use the ones below.

---

## Step 5 — Connect Local Repo to GitHub & Push

Copy your repo URL from GitHub (looks like `https://github.com/YOUR_USERNAME/earthquake-intelligence-system.git`), then run:

```bash
git remote add origin https://github.com/YOUR_USERNAME/earthquake-intelligence-system.git
git branch -M main
git push -u origin main
```

GitHub will ask for your credentials:
- **Username**: your GitHub username
- **Password**: use a Personal Access Token (PAT), NOT your GitHub password

### Creating a Personal Access Token (PAT)
1. GitHub → top-right avatar → **Settings**
2. Left sidebar → **Developer settings** → **Personal access tokens** → **Tokens (classic)**
3. Click **"Generate new token (classic)"**
4. Give it a name, set expiry, check **`repo`** scope
5. Click **Generate token** — copy it immediately (shown only once)
6. Paste it as the password when Git asks

---

## Step 6 — Verify on GitHub

Visit `https://github.com/YOUR_USERNAME/earthquake-intelligence-system`

You should see all your files live. ✅

---

## Step 7 — Future Updates (Push Changes)

Every time you update `app.py` or any file:

```bash
git add .
git commit -m "describe what you changed"
git push
```

---

---

# PART 2 — DOCKERIZE & RUN

---

## Prerequisites

Install **Docker Desktop**: https://www.docker.com/products/docker-desktop/

- Windows: requires WSL 2 (installer will guide you)
- macOS: standard .dmg install
- After install, launch Docker Desktop and wait for the whale icon to turn green

Verify:
```bash
docker --version
```

---

## Step 1 — Build the Docker Image

In the VS Code terminal, navigate to your project folder:

```bash
cd "C:\Users\asain\OneDrive\Desktop\New folder\kaggle datasets\files"
```

Build the image (the `.` means "use this folder"):

```bash
docker build -t earthquake-app .
```

You will see Docker pulling the Python base image and installing packages.
First build takes ~3–5 minutes. Output ends with:

```
Successfully built abc123def456
Successfully tagged earthquake-app:latest
```

---

## Step 2 — Run the Container

```bash
docker run -p 8501:8501 earthquake-app
```

What this means:
- `-p 8501:8501` — maps port 8501 inside the container to port 8501 on your machine
- `earthquake-app` — the image name you built

Open your browser at: **http://localhost:8501**

The app works exactly like before, now running inside Docker. ✅

---

## Step 3 — Run in Background (Detached Mode)

If you want Docker to run in the background without occupying your terminal:

```bash
docker run -d -p 8501:8501 --name eis-app earthquake-app
```

To stop it later:
```bash
docker stop eis-app
```

To start it again:
```bash
docker start eis-app
```

To remove the container:
```bash
docker rm eis-app
```

---

## Step 4 — Useful Docker Commands

| Command | What it does |
|---------|-------------|
| `docker images` | List all built images |
| `docker ps` | Show running containers |
| `docker ps -a` | Show all containers (including stopped) |
| `docker logs eis-app` | View app logs |
| `docker stop eis-app` | Stop the container |
| `docker rm eis-app` | Delete the container |
| `docker rmi earthquake-app` | Delete the image |

---

## Step 5 — Rebuild After Code Changes

If you update `app.py`, rebuild the image:

```bash
docker build -t earthquake-app .
docker stop eis-app
docker rm eis-app
docker run -d -p 8501:8501 --name eis-app earthquake-app
```

---

---

# PART 3 — PUSH DOCKER IMAGE TO DOCKER HUB (Optional)

Share your Docker image publicly like GitHub but for containers.

---

## Step 1 — Create Docker Hub Account

Sign up at https://hub.docker.com

---

## Step 2 — Login from Terminal

```bash
docker login
```

Enter your Docker Hub username and password.

---

## Step 3 — Tag and Push

```bash
docker tag earthquake-app YOUR_DOCKERHUB_USERNAME/earthquake-app:latest
docker push YOUR_DOCKERHUB_USERNAME/earthquake-app:latest
```

---

## Step 4 — Anyone Can Now Pull & Run Your App

```bash
docker pull YOUR_DOCKERHUB_USERNAME/earthquake-app:latest
docker run -p 8501:8501 YOUR_DOCKERHUB_USERNAME/earthquake-app:latest
```

---

---

# SUMMARY CHEATSHEET

## GitHub
```bash
git init
git add .
git commit -m "your message"
git remote add origin https://github.com/USERNAME/REPO.git
git branch -M main
git push -u origin main

# Future updates:
git add . && git commit -m "update" && git push
```

## Docker
```bash
# Build
docker build -t earthquake-app .

# Run
docker run -p 8501:8501 earthquake-app

# Run in background
docker run -d -p 8501:8501 --name eis-app earthquake-app

# Stop / remove
docker stop eis-app && docker rm eis-app
```

## Docker Hub
```bash
docker login
docker tag earthquake-app USERNAME/earthquake-app:latest
docker push USERNAME/earthquake-app:latest
```
