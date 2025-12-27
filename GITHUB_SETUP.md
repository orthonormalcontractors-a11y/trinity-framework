# GitHub Setup Instructions

## ✅ Files Committed

All files have been committed to git **except HTML files** (as requested).

## 🚀 Push to GitHub

### Step 1: Create GitHub Repository

1. Go to [GitHub](https://github.com) and sign in
2. Click the **+** icon → **New repository**
3. Repository name: `trinity-framework` (or your preferred name)
4. Description: `OTR-based computational framework for sequence-structure-intervention modeling`
5. Choose **Public** or **Private**
6. **DO NOT** initialize with README, .gitignore, or license (we already have these)
7. Click **Create repository**

### Step 2: Update Remote and Push

**Note:** A placeholder remote is already configured. Update it with your actual repository URL:

Run these commands in your terminal:

```bash
cd "/Users/amy/OTR DNA"

# Remove the placeholder remote
git remote remove origin

# Add your GitHub repository (replace YOUR_USERNAME and REPO_NAME)
git remote add origin https://github.com/YOUR_USERNAME/trinity-framework.git

# Push to GitHub
git branch -M main
git push -u origin main
```

**Or if you prefer SSH:**
```bash
git remote set-url origin git@github.com:YOUR_USERNAME/trinity-framework.git
git push -u origin main
```

### Step 3: Verify

1. Go to your GitHub repository
2. Check that all files are there (except HTML files)
3. Verify `web/index.html` is NOT in the repository

## 📝 What's Included

✅ All Python code (`trinity/`, `trinity_app.py`, etc.)
✅ Configuration files (`requirements.txt`, `pyproject.toml`)
✅ Documentation (`docs/`, `README.md`, etc.)
✅ Examples (`examples/`)
✅ Scripts (`run.sh`, `deploy.sh`, etc.)
✅ Website assets (CSS, JS, images) - **but NOT HTML**

❌ HTML files are excluded (as requested)

## 🔄 Future Updates

To push future changes:

```bash
cd "/Users/amy/OTR DNA"
git add -A
git commit -m "Your commit message"
git push
```

## 📋 Current Status

- ✅ Git repository initialized
- ✅ .gitignore updated (excludes *.html)
- ✅ All files committed (except HTML)
- ⏳ Ready to push to GitHub

## 🔍 Check What Will Be Pushed

To see what files are tracked (excluding HTML):

```bash
git ls-files | grep -v "\.html$"
```

To see what's ignored:

```bash
git status --ignored | grep "\.html"
```

