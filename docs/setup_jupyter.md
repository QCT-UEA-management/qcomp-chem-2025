# Setting up Jupyter Notebook

The idea as usual is set Jupyter Notebook server  on the cluster and then tunnel the web interface back to your local machine via SSH. 

## Step 1 – Connect to the Cluster 

```bash
ssh -J <username>@qclogin.srv.lrz.de <username>@qlm2.for.lrz.de
```

## Step 2 – Install uv and Python 3.11

```bash
# Install uv (Python package/dependency manager)
curl -LsSf https://astral.sh/uv/install.sh | sh
# or 
wget -qO- https://astral.sh/uv/install.sh | sh
uv python install 3.11
```


💡 Comments:

`uv` is very fast and works well on QLM2. Follow the [official documentation](https://docs.astral.sh/uv/getting-started/installation/) for more details.

## Step 3 – Clone the repository

Create a folder and clone 

```bash
mkdir training_qcc
cd training_qcc
git clone git@gitlab-int.srv.lrz.de:qct-training/qsim-fermions.git
```

💡 Comments:

If the repository is not public, students will need access credentials. Alternatively, instructors can pre-copy the repo for all students.

## Step 4 – Virtual environment & install packages

```bash
uv venv --python python@3.11
source .venv/bin/activate
uv pip sync requirements_qlm.lock
```


## Step 5 – Start Jupyter Lab

```bash
jupyter lab --no-browser --port=8888
```

💡 Comments:

Execute this when the python virtual environment is activated (step 4). 

You will get something like this at the end:

```bash
http://127.0.0.1:8888/lab?token=6a48ab…
```


## Step 6 – SSH tunneling

On your local laptop in a second terminal

```bash
ssh -J <username>@qclogin.srv.lrz.de -L 8888:localhost:8888 <username>@qlm2.for.lrz.de
```

-L 8888:localhost:8888 → map local port 8888 to the cluster’s port 8888.

## Step 7 – Open in your browser

Now on your local machine, open:

```bash
http://localhost:8888
```

Paste the token from step 5, and JupyterLab will open.
Use the left panel to navigate to the training folder, and open a notebook. The kernel (corresponding to the Python virtual environment you created in step 4) should be activated. 