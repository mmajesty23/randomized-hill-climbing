import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mlrose_hiive import CustomFitness
from mlrose_hiive import DiscreteOpt
from mlrose_hiive import random_hill_climb

seed = 2802513003
np.random.seed(seed)

# list hanya untuk kebutuhan presentasi
products = [
    "Apple iPhone 17 Pro Max 256GB",
    "Samsung Galaxy S25 Ultra 512GB",
    "Sony WH-1000XM5 Noise Cancelling Headphone",
    "Canon EOS R8 Mirrorless Camera",
    "Apple Watch Series 10 Titanium Edition",
    "Logitech MX Mechanical Keyboard",
    "Razer Viper V3 Pro Wireless Mouse",
    "ASUS ProArt Display 27” 4K Monitor",
    "Epson EcoTank L3250 Printer",
    "Xiaomi Pad 7 Pro 12.7-inch Tablet",
    "TP-Link Archer AX90 Wi-Fi 6 Router",
    "Anker PowerCore 20000mAh Powerbank",
    "JBL Charge 6 Portable Bluetooth Speaker",
    "Samsung 990 PRO 2TB NVMe SSD",
    "Seagate Barracuda 4TB Hard Drive",
    "Logitech Brio 4K Ultra HD Webcam",
    "Shure MV7 USB Podcast Microphone",
    "Ulanzi MT-61 Aluminum Tripod",
    "Sandisk Ultra Dual Drive 128GB USB 3.2",
    "LG OLED C4 55-inch 4K Smart TV"
]


profit = np.random.randint(50,500, size=20)


# fitness function criteria
def calc_total_profit(state):
  total_product = np.sum(state)
  if total_product <= 10: 
    total_profit = np.sum(profit * state)
  else :
    total_profit = 0
  return total_profit

# Problem:
# Dari "20 produk unggulan", hanya "10 produk" yang bisa ditampilkan karena keterbatasan slot promosi..... "memaksimalkan" total profit
# dari brief diatas: 
# length = 20 
# maximize = True
# max_val = 2

# ----- SET UP ----
fitness_fn = CustomFitness(calc_total_profit)
problem = DiscreteOpt(length=20, fitness_fn=fitness_fn, maximize=True, max_val=2)

# jalankan algo
best_state, best_fitness, fitness_curve = random_hill_climb(problem, max_attempts=100, max_iters=1000, random_state=seed, restarts=10, curve=True) # 4 digit akhir nim = 3003 (ganjil)

# Result - Pandas
df = pd.DataFrame({
    "product": products,
    "profit (juta)": profit,
    "dipilih (1 = true)": best_state
})

prod_terpilih = df[df["dipilih (1 = true)"] == 1]

print("-------summary------")

print("Kombinasi Produk Terpilih")
print(prod_terpilih)
print(f"profit maksimal: {best_fitness} juta")
print(f"total produk terpilih: {len(prod_terpilih)}")

# Visualisasi learning curve
plt.figure(figsize=(8, 5))
plt.plot(fitness_curve, marker='o', linewidth=2)
plt.title("Fitness Curve - Randomized Hill Climbing", pad=15)
plt.xlabel("Iterasi")
plt.ylabel("Nilai Fitness (Total Profit)", )
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.legend(["Highest top (hasil terbaik)",
            "Local Optima"], loc="lower right")
plt.show()