import glob
import os
import re


def find_latest_checkpoint(folder):
    files = glob.glob(os.path.join(folder, "*.ckpt"))
    if not files:
        return None
    return max(files, key=os.path.getmtime)

def find_best_checkpoint(folder, monitor_metric="train_loss", mode="min"):
    """
    Trova il miglior checkpoint in una cartella basandosi sul nome del file.

    Args:
        folder (str): Percorso della cartella checkpoints.
        monitor_metric (str): La metrica scritta nel nome del file (es. 'val_loss', 'val_f1').
        mode (str): 'min' se cerchi il valore più basso (es. loss),
                    'max' se cerchi il più alto (es. accuracy, f1).
    """
    # Trova tutti i file .ckpt
    files = glob.glob(os.path.join(folder, "*.ckpt"))
    if not files:
        return None

    best_file = None
    # Imposta il valore iniziale al "peggiore" possibile
    best_value = float('inf') if mode == "min" else float('-inf')

    # Regex per trovare il numero dopo il nome della metrica
    # Cerca: nome_metrica=numero (gestisce interi e float)
    pattern = re.compile(rf"{monitor_metric}=([-+]?\d*\.\d+|\d+)")

    for f in files:
        filename = os.path.basename(f)
        match = pattern.search(filename)

        if match:
            # Estrai il valore numerico
            value = float(match.group(1))

            if mode == "min":
                if value < best_value:
                    best_value = value
                    best_file = f
            elif mode == "max":
                if value > best_value:
                    best_value = value
                    best_file = f

    if best_file:
        print(f"Miglior checkpoint trovato: {os.path.basename(best_file)} ({monitor_metric}={best_value})")
    else:
        print(f"Nessun checkpoint trovato con la metrica '{monitor_metric}' nel nome.")

    return best_file