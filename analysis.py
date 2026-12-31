# %% Load the tools and check the physics
import os
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error
from cosmology import c, H, luminosity_distance, distance_modulus

print(H(0, 67.4, 0.315))
print(H(1, 67.4, 0.315))
print(luminosity_distance(1, 67.4, 0.315))
print(luminosity_distance(1,67.4,1))
print(distance_modulus(1, 67.4, 0.315))
print(distance_modulus(1, 67.4, 1))

# %% Load the real supernovae
url = "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVAR/Pantheon%2BSH0ES.dat"
os.makedirs("data", exist_ok=True)
if not os.path.exists("data/pantheon.dat"):
    urllib.request.urlretrieve(url, "data/pantheon.dat")

df = pd.read_csv("data/pantheon.dat", sep= r"\s+")
print(df.shape)
print(df[["CID", "zHD", "MU_SH0ES", "MU_SH0ES_ERR_DIAG"]].head())

# %% Draw the Hubble diagram
x = df["zHD"]
y = df["MU_SH0ES"]
plt.figure(figsize=(12,6))
plt.scatter(x, y, color = "Blue", s=5, label= "Supernovae")
zs = np.linspace(0.001, 2.3, 200)
mu_dark = [distance_modulus(z, 73, 0.315) for z in zs]
mu_matter = [distance_modulus(z, 73, 1) for z in zs]
plt.plot(zs, mu_dark, color= "red", label="With dark energy")
plt.plot(zs, mu_matter, color= "black", linestyle = "--", label = "Matter only")
plt.xlabel("Redshift")
plt.ylabel("Distance modulus")
plt.title("Hubble diagram")
plt.legend()
plt.savefig("images/hubble_diagram.png")
plt.show()

# %% Split the supernovae into training and test sets
omega_matter = 0.35
df["log_z"] = np.log10(df["zHD"])
X = df[["log_z"]]
y = df["MU_SH0ES"]
print(X.shape, y.shape)

splitter = GroupShuffleSplit(n_splits= 1, test_size= 0.2, random_state= 42)
train_idx, test_idx = next(splitter.split(X, y, groups= df["CID"]))
X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]
y_train = y.iloc[train_idx]
err = df["MU_SH0ES_ERR_DIAG"]
err_train = err.iloc[train_idx]
print(X_train.shape, y_train.shape)
print(err_train.shape)

# %% Train the AI, with no physics
gp = GaussianProcessRegressor(alpha= err_train.to_numpy()**2)
gp.fit(X_train, y_train)
guess, unsure = gp.predict(X_test, return_std= True)
mae = mean_absolute_error(y_test, guess)
print("AI:", round(mae, 4))

# %% Score the physics on the same supernovae
z_test = df["zHD"].iloc[test_idx]
guess_dark = [distance_modulus(z, 73, omega_matter) for z in z_test]
guess_matter = [distance_modulus(z, 73, 1) for z in z_test]
mae_dark = mean_absolute_error(y_test, guess_dark)
mae_matter = mean_absolute_error(y_test, guess_matter)
print("with dark energy:", round(mae_dark, 4))
print("matter only:", round(mae_matter, 4))

# %% Turn the AI's curve into an expansion rate
z_grid = np.linspace(0.01, 2.2, 400)
grid = pd.DataFrame({"log_z": np.log10(z_grid)})
mu_ai = gp.predict(grid)

def growth(mu):
    D = 10**((mu - 25)/5)
    comoving_ai = (D/(1+z_grid))
    slope =  np.gradient(comoving_ai, z_grid)
    H_ai = c / slope
    return  (H_ai/(1+z_grid))

growth_ai = growth(mu_ai)
print(growth_ai[0], growth_ai[89])
print(growth(mu_ai+1)[89])

# %% Work out how sure the AI is
samples = gp.sample_y(grid, n_samples= 200, random_state=42)
print(samples.shape)
results = [growth(samples[:, i]) for i in range(200)]
print(len(results), len(results[0]))
low, high = np.percentile(results,[2.5, 97.5], axis= 0)
print(low[89], high[89])

# %% Compare the AI with the physics
dark_energy = (H(z_grid, 73, omega_matter)/ (1+z_grid))
matter_only = (H(z_grid, 73, 1) / (1+z_grid))

plt.figure(figsize=(12,6))
plt.plot(z_grid, growth_ai, label= "Growth of expansion (AI)", color = "blue")
plt.plot(z_grid, dark_energy, label = "Physics with dark energy", color = "red")
plt.plot(z_grid, matter_only, label = "Matter only", linestyle= "--", color = "orange")
plt.fill_between(z_grid, low, high, color= "blue", alpha= 0.2, label="AI 95% range" )
plt.xlabel("Redshift (further right = back in time)")
plt.ylabel("Expansion speed, H(z)/(1+z)")
plt.title("AI model finds the universe's acceleration with zero knowledge of physics")
plt.legend()
plt.savefig("images/ai_vs_physics.png")
plt.show()
