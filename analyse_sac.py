# analyse_sac.py

import numpy as np
import torch
from stable_baselines3 import SAC


# ============================================================
# Einstellungen
# ============================================================

MODEL_FILE = "furuta_run50k_5.zip"  # Pfad zum trainierten Modell
#MODEL_FILE = "furuta_swingup_finetuned_2"
#MODEL_FILE = "furuta_swingup_sac_2.zip"
# Zustand, für den die Berechnung nachvollzogen werden soll
X = np.array(
    [0.0, 0.0, np.pi/2, 0.0, 0.0],
    dtype=np.float32
)


# ============================================================
# Modell laden
# ============================================================

model = SAC.load(MODEL_FILE)

actor = model.actor


print("=" * 70)
print("SAC-Modell")
print("=" * 70)

print(model.policy)


# ============================================================
# Parameter des Actors
# ============================================================

print("\n")
print("=" * 70)
print("ACTOR - PARAMETER")
print("=" * 70)

total_parameters = 0

for name, parameter in actor.named_parameters():

    n = parameter.numel()
    total_parameters += n

    print()
    print(f"{name}")
    print(f"  Shape: {tuple(parameter.shape)}")
    print(f"  Anzahl Parameter: {n}")

    # Bei kleinen Tensoren Werte ausgeben
    if n <= 50:
        print("  Werte:")
        print(parameter.detach().cpu().numpy().transpose())

print()
print(f"Gesamtzahl Actor-Parameter: {total_parameters}")


# ============================================================
# Gewichtsmatrizen explizit ausgeben
# ============================================================

print("\n")
print("=" * 70)
print("GEWICHTSMATRIZEN")
print("=" * 70)

np.savetxt('W1.txt', actor.latent_pi[0].weight.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('W2.txt', actor.latent_pi[2].weight.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('b1.txt', actor.latent_pi[0].bias.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('b2.txt', actor.latent_pi[2].bias.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('W_mu.txt', actor.mu.weight.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('b_mu.txt', actor.mu.bias.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('W_log_std.txt', actor.log_std.weight.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('b_log_std.txt', actor.log_std.bias.detach().cpu().numpy(), fmt='%f', delimiter=' ')

np.savetxt('Q11.txt', model.critic.qf0[0].weight.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('Q12.txt', model.critic.qf0[2].weight.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('Q13.txt', model.critic.qf0[4].weight.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('Q21.txt', model.critic.qf1[0].weight.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('Q22.txt', model.critic.qf1[2].weight.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('Q23.txt', model.critic.qf1[4].weight.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('b_Q11.txt', model.critic.qf0[0].bias.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('b_Q12.txt', model.critic.qf0[2].bias.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('b_Q13.txt', model.critic.qf0[4].bias.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('b_Q21.txt', model.critic.qf1[0].bias.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('b_Q22.txt', model.critic.qf1[2].bias.detach().cpu().numpy(), fmt='%f', delimiter=' ')
np.savetxt('b_Q23.txt', model.critic.qf1[4].bias.detach().cpu().numpy(), fmt='%f', delimiter=' ')


print("\n")
print("=" * 70)
print("Der Critic:")
print("=" * 70)
critic = model.critic

for name, param in critic.named_parameters():
    print(name, param.shape)


