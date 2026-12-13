"""ARP: an experiment platform prototype on Modal (the apps and stores on Modal keep the old name mimicplat).

Every experiment is a JSON spec. Before it runs, the platform quotes its cost from measured history (or from a short
calibration run on the target hardware); while it runs, a supervisor inside the cloud job bills it live and stops it
on a budget cap, a stall or a numerical blow-up; afterwards the registry keeps quote and actual cost side by side.
See arp/plat/README.md."""
