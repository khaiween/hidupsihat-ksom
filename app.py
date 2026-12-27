"""HidupSihat Malaysia - member grouping and programme recommendation (KSOM prototype)."""
import pickle, numpy as np, pandas as pd, streamlit as st
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
st.set_page_config(page_title='HidupSihat Programme Recommender', page_icon='🏃', layout='wide')
m=pickle.load(open('model.pkl','rb')); F=m['features']; lo,hi=m['scaler_min'],m['scaler_max']; W=m['weights']; NC=m['neuron_cluster']
LABELS,BLURB=m['labels'],m['blurb']
def recommend_individual(row):
    z={f:(row[f]-m['means'][f])/m['sds'][f] for f in F}; out=[]
    for name,rule in m['rules']:
        sc=np.mean([s*z[f] for f,s in rule.items()])
        if sc>=0.25: out.append((sc,name))
    return [n for _,n in sorted(out,reverse=True)[:2]]
st.title('HidupSihat Malaysia: Member Grouping and Programme Recommender')
st.caption('Kohonen Self-Organising Map (10x10 grid, 5 member groups) trained on 500 members. Prototype for STINK3014 Assignment 2.')
with st.sidebar:
    st.header('Member lifestyle information')
    v={}
    v['Age']=st.number_input('Age',20,60,35)
    v['BMI']=st.number_input('BMI',10.0,45.0,25.0,0.1)
    v['Workout_Freq']=st.slider('Workout days per week',0,7,3)
    v['Avg_Steps']=st.number_input('Average daily steps',0,30000,7000,100)
    v['Monthly_Spend']=st.number_input('Monthly spend on fitness services (RM)',0,1000,150,5)
    v['Stress_Level']=st.slider('Stress level (1-10)',1,10,5)
    v['Sleep_Hours']=st.number_input('Sleep hours per night',0.0,14.0,6.5,0.1)
    v['Diet_Quality']=st.slider('Diet quality (1-10)',1,10,5)
    go=st.button('Predict group',type='primary')
if go:
    raw=np.array([v[f] for f in F],float); out=[f for f,x,a,b in zip(F,raw,lo,hi) if x<a or x>b]
    x=np.clip((raw-lo)/(hi-lo),0,1); d=np.linalg.norm(W-x,axis=2); bx,by=np.unravel_index(d.argmin(),d.shape); c=int(NC[bx,by])
    prof=m['cluster_profile'][c]
    st.subheader(f'Predicted group: Cluster {c} - {LABELS[c]}')
    st.write(BLURB[c])
    if out: st.warning('Outside the range seen in the 500 training members ('+', '.join(out)+'): values were capped to the training range before matching, so treat this result with caution.')
    st.write(f'Best matching neuron on the map: ({bx}, {by}). Distance to that neuron: {d[bx,by]:.3f} (typical training distance is about {m["params"].get("qe",0.40):.2f}).')
    a,b=st.columns(2)
    with a:
        st.markdown('#### Recommended programme(s)')
        st.success('**Group programme:** '+prof['programme'][0])
        for p in prof['programme'][1:]: st.info('Also consider (group): '+p)
        extra=[p for p in recommend_individual(v) if p not in prof['programme']]
        for p in extra: st.info('Based on this member\'s own values: '+p)
        if not extra and not prof['programme']: st.info(m['balanced'])
        st.markdown('#### Group average profile')
        st.dataframe(pd.DataFrame({'Group mean':prof['mean'],'This member':v}).round(1))
    with b:
        fig,ax=plt.subplots(figsize=(5,4.6)); pal=plt.cm.Set2(np.arange(5))
        ax.imshow(NC.T,cmap=matplotlib.colors.ListedColormap(pal[:5]),origin='lower',extent=(0,10,0,10),alpha=.85)
        ax.scatter(bx+.5,by+.5,s=300,c='k'); ax.text(bx+.5,by+.5,'X',color='w',ha='center',va='center',fontweight='bold')
        ax.set_title('Position on the KSOM map'); ax.set_xlabel('neuron x'); ax.set_ylabel('neuron y')
        ax.legend(handles=[matplotlib.patches.Patch(color=pal[i],label=f'{i}: {LABELS[i][:22]}') for i in range(5)],loc='upper center',bbox_to_anchor=(0.5,-0.15),fontsize=6,ncol=2)
        st.pyplot(fig)
else:
    st.info('Enter a member\'s details in the sidebar and press **Predict group**.')
st.divider()
with st.expander('About the groups'):
    rows=[{'Cluster':c,'Label':LABELS[c],'Members':p['size'],'Programme':'; '.join(p['programme']),**{k:round(v,1) for k,v in p['mean'].items()}} for c,p in m['cluster_profile'].items()]
    st.dataframe(pd.DataFrame(rows),hide_index=True)
    st.caption('Groups are weakly separated (silhouette about 0.11), so a recommendation is a starting point for a coach, not a diagnosis. No data leaves this page.')
