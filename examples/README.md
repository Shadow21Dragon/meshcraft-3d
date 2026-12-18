# Examples

Procedural test meshes are generated, not downloaded:

```bash
python scripts/make_test_meshes.py examples/generated
# sphere.obj/.stl       icosphere, 642 vertices / 1280 faces
# torus.obj/.stl        torus,     4608 vertices / 9216 faces
# noisy_sphere.obj/.stl noise-displaced icosphere (seed 7)
```

Then: `meshcraft benchmark --meshes examples/generated --output-dir bench`
or open the Streamlit UI (`streamlit run app.py`) and upload one.
