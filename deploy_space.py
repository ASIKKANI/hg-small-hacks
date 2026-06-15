import os
from huggingface_hub import HfApi, login

def deploy():
    # Retrieve the token
    token = os.getenv("HF_TOKEN")
    
    if not token:
        # Check if the user has a token saved locally or print instructions
        print("Error: Hugging Face token not found. Please set the HF_TOKEN environment variable.")
        return

    print("Logging into Hugging Face...")
    login(token=token)
    
    api = HfApi()
    user_info = api.whoami()
    username = user_info["name"]
    print(f"Logged in successfully as: {username}")
    
    space_name = f"{username}/radio-liminal-3d"
    print(f"Creating Hugging Face Space repository: {space_name}...")
    
    try:
        # Create a new Gradio Space
        api.create_repo(
            repo_id=space_name,
            repo_type="space",
            space_sdk="gradio", # Set the SDK to Gradio
            exist_ok=True       # If it already exists, that's fine
        )
        print(f"Space repository {space_name} is ready.")
    except Exception as e:
        print(f"Error creating space repository: {e}")
        return

    # We will upload only the app file and the requirements file to the space.
    # We do NOT want to upload the massive .venv or the training datasets.
    print("Uploading app.py and requirements.txt to Hugging Face Space...")
    try:
        # Upload app.py
        api.upload_file(
            path_or_fileobj="./app.py",
            path_in_repo="app.py",
            repo_id=space_name,
            repo_type="space",
            commit_message="Deploy Radio Liminal 3D app"
        )
        
        # Upload requirements.txt
        api.upload_file(
            path_or_fileobj="./requirements.txt",
            path_in_repo="requirements.txt",
            repo_id=space_name,
            repo_type="space",
            commit_message="Deploy requirements.txt"
        )
        
        # Upload README.md (configures Space Gradio version)
        api.upload_file(
            path_or_fileobj="./README.md",
            path_in_repo="README.md",
            repo_id=space_name,
            repo_type="space",
            commit_message="Deploy README.md metadata"
        )
        
        print("\n" + "="*50)
        print("SUCCESS! Your 3D Backrooms Game has been deployed to the cloud!")
        print(f"Open this URL to play: https://huggingface.co/spaces/{space_name}")
        print("="*50)
    except Exception as e:
        print(f"Error uploading files: {e}")

if __name__ == "__main__":
    deploy()
