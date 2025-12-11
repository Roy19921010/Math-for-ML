import numpy as np
import matplotlib.pyplot as plt

# --- Target distribution: standard Gaussian in R^2 ---
def p_star(x):
    return np.exp(-0.5 * np.dot(x, x))

# --- Random-walk Metropolis function ---
def metropolis_rw(p_target, N, x0, eps):
    x = np.asarray(x0, dtype=float)
    samples = np.zeros((N, 2))

    for i in range(N):
        y = x + eps * np.random.randn(2)
        alpha = min(1.0, p_target(y) / p_target(x))

        if np.random.rand() < alpha:
            x = y

        samples[i] = x

    return samples

# ----------------------------------------
# Start at (0,0)
# ----------------------------------------
samples_0 = metropolis_rw(p_star, N=5000, x0=[0, 0], eps=1.0)

# Scatter of all samples
plt.figure(figsize=(6,6))
plt.scatter(samples_0[:,0], samples_0[:,1], s=3)
plt.title("Samples (N=5000), start at (0,0)")
plt.axis('equal')
plt.grid(True)
plt.show()


# Highlight first 20 samples
plt.figure(figsize=(6,6))
plt.scatter(samples_0[:,0], samples_0[:,1], s=3, alpha=0.2, label='All samples')
plt.scatter(samples_0[:20,0], samples_0[:20,1], color='red', s=40, label='First 20 samples')
plt.title("First 20 samples highlighted (start at (0,0))")
plt.legend()
plt.axis('equal')
plt.grid(True)
plt.show()

plt.savefig('0_0 start point.png', dpi=300) 

# ----------------------------------------
# Start at (7,7)
# ----------------------------------------
samples_7 = metropolis_rw(p_star, N=5000, x0=[7, 7], eps=1.0)

# Scatter of all samples
plt.figure(figsize=(6,6))
plt.scatter(samples_7[:,0], samples_7[:,1], s=3)
plt.title("Samples (N=5000), start at (7,7)")
plt.axis('equal')
plt.grid(True)
plt.show()

# Highlight first 20 samples
plt.figure(figsize=(6,6))
plt.scatter(samples_7[:,0], samples_7[:,1], s=3, alpha=0.2, label='All samples')
plt.scatter(samples_7[:20,0], samples_7[:20,1], color='red', s=40, label='First 20 samples')
plt.title("First 20 samples highlighted (start at (7,7))")
plt.legend()
plt.axis('equal')
plt.grid(True)
plt.show()

plt.savefig('7_7 start point.png', dpi=300) 

eps_values = [0.1, 0.5, 2.0, 5.0]

for eps in eps_values:
    samples = metropolis_rw(p_star, N=5000, x0=[7, 7], eps=eps)

    # FULL SAMPLE SCATTER
    plt.figure(figsize=(6,6))
    plt.scatter(samples[:,0], samples[:,1], s=3)
    plt.title(f"Samples with eps = {eps}")
    plt.axis('equal')
    plt.grid(True)
    
    # Save figure
    plt.savefig(f"samples_eps_{eps}.png", dpi=300)
    plt.close()

    # FIRST 50 SAMPLES HIGHLIGHTED
    plt.figure(figsize=(6,6))
    plt.scatter(samples[:,0], samples[:,1], s=3, alpha=0.2, label="All samples")
    plt.scatter(samples[:50,0], samples[:50,1], s=50, color='red', label="First 50")
    plt.title(f"First 50 samples highlighted (eps = {eps})")
    plt.axis('equal')
    plt.legend()
    plt.grid(True)
    
    # Save figure
    plt.savefig(f"first50_eps_{eps}.png", dpi=300)
    plt.close()