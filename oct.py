import numpy as np
import matplotlib.pyplot as plt

# Circle radius
R = 1.0

# Circle param
theta = np.linspace(0, 2*np.pi, 400)
x = R * np.cos(theta)
y = R * np.sin(theta)

# 8 evenly spaced points on circle
n = 8
angles = np.linspace(0, 2*np.pi, n, endpoint=False)
px = R * np.cos(angles)
py = R * np.sin(angles)

# Midpoint (center)
cx, cy = 0.0, 0.0

# Choose slope for the parallel lines
m = 0.3   # slope

# Compute smallest absolute offset of points from the line family y - m x
vals = np.abs(py - m * px)
min_abs = vals.min()

# Choose b slightly smaller than that minimum so that NO circle point lies between the lines,
b = 0.5 * min_abs

# Check distance from center to line: |b| / sqrt(m^2 + 1) must be < R so lines intersect circle
dist_center_to_line = abs(b) / np.sqrt(m**2 + 1)
if dist_center_to_line >= R:
    raise ValueError("Chosen b would not intersect the circle. Decrease b or use a smaller slope.")

# Build plotting grid for drawing lines (line spans a bit further than circle)
xx = np.linspace(-1.5 * R, 1.5 * R, 400)
y1 = m * xx + b   # upper line
y2 = m * xx - b   # lower line


# A point (x_i,y_i) is in middle if y2(x_i) < y_i < y1(x_i)
in_middle = []
for xi, yi in zip(px, py):
    low = m*xi - b
    high = m*xi + b
    in_middle.append(low < yi < high)

print("Any circle point inside middle strip? ->", any(in_middle))

# Plotting
plt.figure(figsize=(7,7))
plt.plot(x, y, linewidth=2, label="Circle (R=1)")
plt.scatter(px, py, zorder=5, label="8 circle points")
plt.scatter(cx, cy, color='red', zorder=6, label="Center (midpoint)")


# Plot parallel sloped lines
plt.plot(xx, y1, linestyle='--', linewidth=1.5, label=f"x₂ = {m:.3f}x₁ + {b:.3f}")
plt.plot(xx, y2, linestyle='--', linewidth=1.5, label=f"x₂ = {m:.3f}x₁ - {b:.3f}")

# Shade the middle strip between the two lines
plt.fill_between(xx, y2, y1, where=(y1 >= y2), alpha=0.15, edgecolor='none')

# For clarity, mark which points are considered inside the middle strip
for i, (xi, yi) in enumerate(zip(px, py)):
    label = None
    if in_middle[i]:
        plt.scatter(xi, yi, facecolors='none', edgecolors='magenta', s=160, linewidths=2)
        label = "point in middle"
    # annotate index if you want:
    plt.text(xi * 1.05, yi * 1.05, str(i+2), fontsize=9, ha='center', va='center')
# Axis labels
plt.xlabel("x₁", fontsize=14)
plt.ylabel("x₂", fontsize=14)
plt.axis('equal')
plt.xlim(-1.4*R, 1.4*R)
plt.ylim(-1.4*R, 1.4*R)
plt.title("Circle with 8 Points, Center in Middle Region Between Two Sloped Parallel Lines")
plt.legend(loc='upper left')
plt.show()


plt.savefig('oct.png', dpi=300) 