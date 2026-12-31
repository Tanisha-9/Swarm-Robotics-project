# Swarm Robotics — Grid Exploration & Symmetry Breaking Simulator

A **faculty-guided research simulation** and interactive web dashboard for synchronous multi-robot grid exploration with dynamic obstacle handling and symmetry breaking.

Visit at: https://swarm-robotics-project.vercel.app/

## Live Demo Features
- **Interactive High-Contrast Canvas:** Inspect nodes, ranks (`R1`, `R2`, …), blocked obstacles, and forward/backtrack modes clearly.
- **Large Grid & Swarm Support:** Paired slider + numeric controls up to **24×24 grids**, **30 robots**, and **120 blocked nodes**, with **Fast Mode** for instant playback.
- **Click-to-Block Obstacles:** Click any empty node to add or remove a blocked obstacle while BFS keeps the grid connected.
- **Dual Visualization Modes:** Toggle between **Graph / Algorithm Mode** and **Real-Life: Cleaning Agents** mode.
- **Guided Spotlight Tour:** Step-by-step walkthrough (skippable, with keyboard navigation) explaining every control and output.
- **State Export:** Download `state.json` to load generated configurations directly into the Python simulation scripts.

## Demo

### Graph / Algorithm Mode
![Graph view of the swarm exploring the grid](./assets/graph_view.png)

### Real-Life: Cleaning Agents Mode
![Cleaning agents view](./assets/real_example.png)
