# Deployment & GitHub Push Guide

This guide explains how to push your InterDEM-Mobile changes to GitHub and set up GitHub Pages deployment.

## Prerequisites

- **Git** installed on your computer ([download here](https://git-scm.com/))
- **GitHub account** with write access to the repo
- Your changes committed and ready

## Step 1: Install Git (If Not Already Installed)

### Windows
Download and install from https://git-scm.com/download/win

### macOS
```bash
brew install git
```

### Linux (Ubuntu/Debian)
```bash
sudo apt-get install git
```

## Step 2: Configure Git (First Time Only)

```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

## Step 3: Initialize Git Repository (If Needed)

Navigate to the project directory:
```bash
cd C:\JQ\InterDEM\InterDEM-Mobile
```

Check if git is already initialized:
```bash
git status
```

If it's already a repo, skip to Step 4. Otherwise, initialize it:
```bash
git init
git remote add origin https://github.com/7-Jie/InterDEM-Mobile.git
git branch -M main
```

## Step 4: Stage and Commit Changes

Add all changes:
```bash
git add .
```

Create a commit with a descriptive message:
```bash
git commit -m "feat: add remote compute with worker thread pool, health checks, and UI improvements

- Implement worker thread pool for parallel DEM physics stepping
- Add robust socket error handling to prevent server crashes on client disconnect
- Add periodic health check polling to refresh remote CPU info
- Support live particle spawning while remote compute is connected
- Update UI to show 'Remote CPUs: N' when connected to remote device
- Add comprehensive REMOTE_SETUP.md guide for device configuration
- Improve error recovery and connection stability"
```

## Step 5: Push to GitHub

### First Time (or New Branch)
```bash
git push -u origin main
```

### Subsequent Pushes
```bash
git push
```

## Step 6: Enable GitHub Pages Deployment

GitHub Pages will automatically deploy from the `gh-pages` branch. To set this up:

### Option A: Manual Deployment (One-Time)

1. **Build the project**:
   ```bash
   npm run build
   ```

2. **Create/switch to gh-pages branch**:
   ```bash
   git checkout --orphan gh-pages
   ```

3. **Remove all files except dist/**:
   ```bash
   git rm -r --cached .
   git reset --hard
   rm -rf *
   git checkout main -- dist/
   ```

4. **Move dist contents to root**:
   ```bash
   mv dist/* .
   rm -rf dist
   ```

5. **Commit and push**:
   ```bash
   git add .
   git commit -m "Deploy to GitHub Pages"
   git push -u origin gh-pages
   ```

6. **Switch back to main**:
   ```bash
   git checkout main
   ```

### Option B: Automated Deployment (Recommended)

Create `.github/workflows/deploy.yml`:

```yaml
name: Deploy to GitHub Pages

on:
  push:
    branches: [main]
  workflow_dispatch:

jobs:
  build-and-deploy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      
      - name: Setup Node.js
        uses: actions/setup-node@v3
        with:
          node-version: '20'
      
      - name: Install dependencies
        run: npm ci
      
      - name: Build
        run: npm run build
      
      - name: Deploy to GitHub Pages
        uses: peaceiris/actions-gh-pages@v3
        with:
          github_token: ${{ secrets.GITHUB_TOKEN }}
          publish_dir: ./dist
```

Then commit this file:
```bash
git add .github/workflows/deploy.yml
git commit -m "ci: add GitHub Pages deployment workflow"
git push
```

After pushing, GitHub will automatically:
1. Run the workflow on every push to `main`
2. Build the project
3. Deploy the `dist/` folder to the `gh-pages` branch
4. Publish at `https://7-jie.github.io/InterDEM-Mobile/`

## Step 7: Verify Deployment

1. Go to your GitHub repo settings: https://github.com/7-Jie/InterDEM-Mobile/settings
2. Scroll to "Pages" section
3. Verify "Source" is set to "Deploy from a branch" and branch is `gh-pages`
4. Wait for the deployment to complete (check "Actions" tab)
5. Your app will be live at: `https://7-jie.github.io/InterDEM-Mobile/`

## Troubleshooting

### "fatal: 'origin' does not appear to be a 'git' repository"

You may have an existing repo with a different remote. Check and update:
```bash
git remote -v
git remote set-url origin https://github.com/7-Jie/InterDEM-Mobile.git
```

### "Permission denied (publickey)"

Set up SSH keys for GitHub:
```bash
ssh-keygen -t ed25519 -C "your.email@example.com"
# Then add the public key to GitHub: https://github.com/settings/keys
```

Or use HTTPS with a Personal Access Token:
```bash
git remote set-url origin https://<PAT>@github.com/7-Jie/InterDEM-Mobile.git
```

### Deployment Not Updating

1. Check the "Actions" tab in your GitHub repo for build errors
2. Verify `gh-pages` branch exists and has the latest `dist/` contents
3. In repo Settings → Pages, ensure source is set to `gh-pages` branch
4. Clear your browser cache (Ctrl+Shift+Delete or Cmd+Shift+Delete)

## Quick Command Reference

```bash
# Clone repo
git clone https://github.com/7-Jie/InterDEM-Mobile.git
cd InterDEM-Mobile

# Configure (first time)
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"

# Make changes, then:
git add .
git commit -m "Your message"
git push

# Build and deploy
npm run build
# (Automated via GitHub Actions if workflow is set up)
```

---

**Last updated**: May 2026
