run this on your terminal 1st:

pip install streamlit scanpy anndata numpy pandas scipy scikit-learn plotly streamlit-plotly-events kaleido   

or

pip install -r requirements.txt

then:
streamlit run wstreamlit_app.py   

Steps to Deploy

1. Push to GitHub
create a github repo for the project
and then on your terminal run this command one by one
git init
git lfs install
git lfs track "*.h5ad"
git add .gitattributes
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin (repo link)
git push -u origin main

2. Deploy:

Go to share.streamlit.io.

Click "New app".

Select your repository and branch (main).

Set the "Main file path" to wstreamlit_app.py.

Click "Deploy".

