import requests
import json

BASE_URL = "http://localhost:7860"

def test_health():
    print("Testing /health...")
    r = requests.get(f"{BASE_URL}/health")
    print(f"Status: {r.status_code}, Response: {r.json()}")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"

def test_scoring_clamping():
    print("\nTesting /reset and /step for strict (0, 1) scoring...")
    # Reset
    r = requests.post(f"{BASE_URL}/reset", json={"task": "ticket_classify"})
    data = r.json()
    session_id = data["session_id"]
    print(f"Reset successful. Session ID: {session_id}")

    # Correct action (should result in 0.999 after clamping)
    # Based on graders.py, a perfect match in ticket_classify gives 1.0, clamped to 0.999
    # I'll just send a dummy action that I know should be high
    payload = {
        "session_id": session_id,
        "priority": "high",
        "category": "network"
    }
    r = requests.post(f"{BASE_URL}/step", json=payload)
    res = r.json()
    reward = res["reward"]
    print(f"Action: {payload}")
    print(f"Reward: {reward}")
    
    # Verify strict interval
    assert 0.0 < reward < 1.0, f"Reward {reward} is not in (0, 1)"
    if reward > 0.9:
        print("PASS: High reward received and correctly clamped.")
    else:
        print("INFO: Reward received (might not be a perfect match, but clamped).")

    # Incorrect action (should result in 0.001 after clamping if 0.0)
    r = requests.post(f"{BASE_URL}/reset", json={"task": "ticket_classify"})
    session_id = r.json()["session_id"]
    payload = {
        "session_id": session_id,
        "priority": "wrong_priority",
        "category": "wrong_category"
    }
    r = requests.post(f"{BASE_URL}/step", json=payload)
    res = r.json()
    reward = res["reward"]
    print(f"\nWrong Action: {payload}")
    print(f"Reward: {reward}")
    assert 0.0 < reward < 1.0, f"Reward {reward} is not in (0, 1)"
    if reward < 0.1:
        print("PASS: Low reward received and correctly clamped to minimum epsilon.")

if __name__ == "__main__":
    try:
        test_health()
        test_scoring_clamping()
        print("\nALL SERVER TESTS PASSED!")
    except Exception as e:
        print(f"\nTEST FAILED: {e}")
