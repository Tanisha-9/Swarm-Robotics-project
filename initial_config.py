import random
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ------------------ GRID GRAPH ------------------

class GridGraph:
    def __init__(self, rows, cols):
        self.rows = rows
        self.cols = cols
        self.nodes = [(i, j) for i in range(rows + 1)
                             for j in range(cols + 1)]

# ------------------ ROBOT ------------------

class Robot:
    def __init__(self, robot_id, position):
        self.robot_id = robot_id
        self.position = position
        self.rank = None

    def __repr__(self):
        return f"Robot {self.robot_id} at {self.position} (rank={self.rank})"

# ------------------ SYMMETRY CHECK ------------------

def reflect_horizontal(positions, rows):
    return {(rows - x, y) for (x, y) in positions}

def reflect_vertical(positions, cols):
    return {(x, cols - y) for (x, y) in positions}

def rotate_180(positions, rows, cols):
    return {(rows - x, cols - y) for (x, y) in positions}

def is_symmetric(positions, rows, cols):
    pos_set = set(positions)
    return (
        pos_set == reflect_horizontal(pos_set, rows)
        or pos_set == reflect_vertical(pos_set, cols)
        or pos_set == rotate_180(pos_set, rows, cols)
    )

# ------------------ ASYMMETRIC PLACEMENT ------------------

def place_robots_asymmetric(grid, num_robots):
    anchor = (0, 0)

    for _ in range(500):
        remaining = list(set(grid.nodes) - {anchor})
        sampled = random.sample(remaining, num_robots - 1)
        positions = [anchor] + sampled

        if not is_symmetric(positions, grid.rows, grid.cols):
            return [Robot(i + 1, pos) for i, pos in enumerate(positions)]

    raise RuntimeError("Failed to find asymmetric placement")

# ------------------ BLOCK NODES PLACEMENT ------------------

def get_4_neighbors(position, grid):
    x, y = position
    neighbors = []
    for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nx, ny = x + dx, y + dy
        if 0 <= nx <= grid.rows and 0 <= ny <= grid.cols:
            neighbors.append((nx, ny))
    return neighbors

def is_connected(grid, blocked_nodes, robot_positions):
    walkable = set(grid.nodes) - set(blocked_nodes)
    if not walkable:
        return False
    start = robot_positions[0]
    visited = {start}
    queue = [start]
    while queue:
        current = queue.pop(0)
        for neighbor in get_4_neighbors(current, grid):
            if neighbor in walkable and neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return len(visited) == len(walkable)

def place_blocks(grid, num_blocks, robot_positions):
    if num_blocks == 0:
        return set()
    available = set(grid.nodes) - set(robot_positions)
    if num_blocks > len(available):
        raise ValueError(f"Cannot block {num_blocks} nodes. Only {len(available)} available.")
    for attempt in range(500):
        blocked = set(random.sample(list(available), num_blocks))
        if is_connected(grid, blocked, robot_positions):
            return blocked
    raise RuntimeError("Failed to find valid block placement that keeps grid connected")

# ------------------ RANK COMPUTATION ------------------

def traversal_orders(grid):
    R, C = grid.rows, grid.cols
    return [
        [(x, y) for x in range(0, R + 1) for y in range(0, C + 1)],
        [(x, y) for x in range(0, R + 1) for y in range(C, -1, -1)],
        [(x, y) for x in range(R, -1, -1) for y in range(0, C + 1)],
        [(x, y) for x in range(R, -1, -1) for y in range(C, -1, -1)]
    ]

def compute_ranks(grid, robots):
    positions = {r.position for r in robots}
    robot_map = {r.position: r for r in robots}

    best_string = ""
    best_order = None

    for order in traversal_orders(grid):
        s = ''.join('1' if n in positions else '0' for n in order)
        rs = s[::-1]

        if s > best_string:
            best_string = s
            best_order = order
        if rs > best_string:
            best_string = rs
            best_order = list(reversed(order))

    rank = 1
    for node in best_order:
        if node in robot_map:
            robot_map[node].rank = rank
            rank += 1

# ------------------ VISUALIZATION ------------------

def plot_grid(grid, robots, blocked_nodes, show_ranks=False, filename="output.png", title=""):

    marked_positions = {}
    if show_ranks:
        marked_positions = {r.position: r.rank for r in robots if r.rank is not None}

    scale = max(grid.rows, grid.cols)
    fig_size = max(6, scale * 0.45)
    robot_size = max(30, int(350 - scale * 9))
    font_size = max(3, 9 - scale // 5)

    fig, ax = plt.subplots(figsize=(fig_size, fig_size))

    # Grid lines
    for x in range(grid.rows + 1):
        ax.plot([0, grid.cols], [x, x], 'k-', linewidth=1)
    for y in range(grid.cols + 1):
        ax.plot([y, y], [0, grid.rows], 'k-', linewidth=1)

    # Draw all squares (marked with ranks OR blocked in gray)
    for (x, y) in grid.nodes:
        px = y
        py = grid.rows - x
        size = 0.28

        # Determine square appearance
        if (x, y) in blocked_nodes:
            # Gray square for blocked nodes
            square = Rectangle(
                (px + 0.12, py - 0.12),
                size,
                size,
                linewidth=0.8,
                edgecolor='black',
                facecolor='gray',
                zorder=2
            )
            ax.add_patch(square)
        elif (x, y) in marked_positions:
            # White square with rank for marked positions
            square = Rectangle(
                (px + 0.12, py - 0.12),
                size,
                size,
                linewidth=0.8,
                edgecolor='black',
                facecolor='white',
                zorder=2
            )
            ax.add_patch(square)

            ax.text(
                px + 0.12 + size / 2,
                py - 0.12 + size / 2,
                str(marked_positions[(x, y)]),
                ha='center',
                va='center',
                fontsize=font_size,
                fontweight='bold',
                zorder=4
            )

    # Small black circles on blocked nodes
    for (x, y) in blocked_nodes:
        ax.scatter(
            y,
            grid.rows - x,
            s=80,
            c='black',
            zorder=3
        )

    # Draw current robot positions
    for r in robots:
        ax.scatter(
            r.position[1],
            grid.rows - r.position[0],
            s=robot_size,
            edgecolors='black',
            linewidths=1.5,
            zorder=5
        )

    ax.set_xlim(-0.3, grid.cols + 0.6)
    ax.set_ylim(-0.3, grid.rows + 0.6)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)

    plt.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close()

# ------------------ SAVE STATE ------------------

def save_state(grid, robots, blocked_nodes, filename="state.json"):
    data = {
        "rows": grid.rows,
        "cols": grid.cols,
        "blocked_nodes": [list(pos) for pos in blocked_nodes],
        "robots": [
            {
                "id": r.rank,          # id = rank so simulation labels match image squares
                "position": list(r.position),
                "rank": r.rank
            } for r in robots
        ]
    }
    with open(filename, "w") as f:
        json.dump(data, f, indent=4)

# ------------------ MAIN ------------------

if __name__ == "__main__":

    rows = int(input("Enter number of rows (cells): "))
    cols = int(input("Enter number of columns (cells): "))
    num_robots = int(input("Enter number of robots: "))
    num_blocks = int(input("Enter number of nodes to block: "))

    grid = GridGraph(rows, cols)
    robots = place_robots_asymmetric(grid, num_robots)
    robot_positions = [r.position for r in robots]
    blocked_nodes = place_blocks(grid, num_blocks, robot_positions)

    print(f"Placed {len(blocked_nodes)} blocked nodes: {blocked_nodes}")

    plot_grid(grid, robots, blocked_nodes, False, "before_ranking.png", "Initial Configuration")
    compute_ranks(grid, robots)
    plot_grid(grid, robots, blocked_nodes, True, "after_ranking.png", "After Symmetry Breaking")
    save_state(grid, robots, blocked_nodes)

    print("Generated:")
    print(" - before_ranking.png")
    print(" - after_ranking.png")
    print(" - state.json")