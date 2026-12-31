# Swarm Robotics — Grid Exploration & Symmetry Breaking Simulator

A **faculty-guided research simulation** and interactive web dashboard for synchronous multi-robot grid exploration with dynamic obstacle handling and symmetry breaking.

## Live Demo Features
- **Interactive High-Contrast Canvas:** Inspect nodes, ranks (`R1`, `R2`, …), blocked obstacles, and forward/backtrack modes clearly.
- **Large Grid & Swarm Support:** Paired slider + numeric controls up to **24×24 grids**, **30 robots**, and **120 blocked nodes**, with **Fast Mode** for instant playback.
- **Click-to-Block Obstacles:** Click any empty node to add or remove a blocked obstacle while BFS keeps the grid connected.
- **Dual Visualization Modes:** Toggle between **Graph / Algorithm Mode** and **Real-Life: Cleaning Agents** mode.
- **Guided Spotlight Tour:** Step-by-step walkthrough (skippable, with keyboard navigation) explaining every control and output.
- **State Export:** Download `state.json` to load generated configurations directly into the Python simulation scripts.

## Repository Contents
- `index.html` — Self-contained interactive frontend simulator (ready for Vercel static deployment).
- `vercel.json` — Clean URL config for Vercel.
- `blockednodes.py` — Stage 1 Python script (asymmetric placement, BFS-connected block placement, 4-traversal canonical ranking). *(Copy your latest local version into this folder before pushing.)*
- `finalbacktrack.py` — Stage 2 Python script (synchronous forward phase, min-heap BFS backtracking, collision resolution). *(Copy your latest local version into this folder before pushing.)*

## Deploy to Vercel
1. Push this folder to a GitHub repository.
2. Go to **vercel.com → Add New → Project** and import the repository.
3. No build command or environment variables are required — click **Deploy**.
