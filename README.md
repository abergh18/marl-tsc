# MARL Traffic Signal Control

This project studies peer rewarding in multi-agent reinforcement learning (MARL) for traffic signal control. It uses SUMO road simulations to compare standard MAPPO with a version where nearby traffic lights can share part of their reward.

The aim is to explore whether traffic lights can learn to work together more effectively when they are able to support nearby junctions. Each traffic light is treated as an independent learning agent that chooses signal phases based on local traffic conditions. The project measures how peer rewarding affects traffic flow, queue lengths, waiting times, and overall rewards compared with standard MARL and simple baselines.

The code includes tools to build traffic networks, train and evaluate agents, run repeatable experiments, and compare results across multiple runs.

## Setup

Install the project dependencies and package in editable mode:

```bash
pip install -r requirements.txt
pip install -e .
```

## Code structure

- `notebooks/single_run.ipynb` runs one experiment and is the simplest place to start.
- `notebooks/batch_run.ipynb` runs repeated experiments for comparison and produces summary results.
- `src/marl_tsc/` contains the simulation setup, traffic environment, MAPPO training code, peer-rewarding wrapper, and evaluation helpers used by both notebooks.

Run a notebook from top to bottom after completing the setup. The notebooks can be used locally or in Google Colab.

## Study

This project was developed for a study on Peer Rewarding in Multi-Agent Reinforcement Learning for Traffic Signal Control.

### Contributions

Andrew Bergh: Conceptualisation, Methodology, Software, Investigation, Writing - Original Draft, Writing - Review and Editing.

Zak Fayle-Waters: Conceptualisation, Methodology, Software, Investigation, Writing - Original Draft, Writing - Review and Editing.

Tom Hull: Conceptualisation, Methodology, Software, Investigation, Writing - Original Draft, Writing - Review and Editing.

Yang Li: Conceptualisation, Software, Writing - Review and Editing

Marco Perez Hernandez: Conceptualisation, Methodology, Writing - Review and Editing, Supervision.