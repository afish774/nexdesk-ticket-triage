import requests
import json
import time

BASE_URL = "http://localhost:7860"

def log_start(task):
    print(f"\n[START] task={task}")

def log_step(step, reward, done):
    print(f"[STEP] step={step} reward={reward:.4f} done={done}")

def run_simulation(task, mocked_actions):
    log_start(task)
    r = requests.post(f"{BASE_URL}/reset", json={"task": task})
    data = r.json()
    session_id = data["session_id"]
    obs = data["observation"]
    
    total_reward = 0.0
    for i, action in enumerate(mocked_actions):
        payload = {"session_id": session_id, **action}
        r = requests.post(f"{BASE_URL}/step", json=payload)
        res = r.json()
        reward = res["reward"]
        done = res["done"]
        total_reward += reward
        log_step(i+1, reward, done)
        if done:
            break
    
    print(f"[END] task={task} total_reward={total_reward:.4f}")

if __name__ == "__main__":
    print("Starting NexDesk Simulation...")
    
    # Task 1: ticket_classify
    run_simulation("ticket_classify", [{"priority": "high", "category": "network"}])
    
    # Task 2: ticket_route (2 steps)
    run_simulation("ticket_route", [
        {"priority": "medium", "category": "software", "team": "helpdesk"},
        {"affected_system": "Internal Dashboard"}
    ])
    
    # Task 3: ticket_resolve (3 steps)
    run_simulation("ticket_resolve", [
        {"priority": "critical", "category": "security", "team": "security"},
        {"affected_system": "Main Gateway", "first_response": "We are investigating the security breach immediately. Please stay calm."},
        {"resolution_steps": ["Isolated bridge", "Reset firewall", "Audit logs"], "sla_hours": 1}
    ])

    print("\nSIMULATION COMPLETE. ENVIRONMENT IS READY.")
