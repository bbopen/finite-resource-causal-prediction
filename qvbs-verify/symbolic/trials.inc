// Bounded real-time dynamic programming trials, with periodic optimistic-core
// solves to deflate end components. Trial arithmetic only determines expansion.
void trials(int root,int budget){
    std::vector<int> visits(nodes.size()+1024),mark(visits);
    int epoch=0;
    while((int)core.size()<budget){
        solve();
        if(nodes[root].u-nodes[root].l<100000)break;
        int limit=std::min(budget,(int)core.size()*2+1024);
        int begin=core.size(),previous=begin,stalled=0;
        while((int)core.size()<limit && stalled<5000){
            epoch++;int s=root;
            std::vector<int> path;
            for(int d=0;d<140 && s>1 && nodes[s].u-nodes[s].l>100;d++){
                expand(s);
                if(nodes.size()>visits.size()){visits.resize(nodes.size()*1.2+1000);mark.resize(visits.size());}
                if(mark[s]==epoch)break;
                mark[s]=epoch;visits[s]++;
                path.push_back(s);
                Val hi=backup(s,true);nodes[s].u=hi;nodes[s].l=backup(s,false);
                double best=-1;int chosen=-1;
                for(int j=nodes[s].start;j<nodes[s].end;j++){
                    auto [a,b,p]=edges[j];
                    Val v=(p*nodes[a].u+(10-p)*nodes[b].u+9)/10;
                    if(v!=hi || v<=nodes[s].l)continue;
                    double wa=(nodes[a].u-nodes[a].l)*(p*.1);
                    double wb=(nodes[b].u-nodes[b].l)*(1.-p*.1);
                    double merit=wa/(1+visits[a])+wb/(1+visits[b]);
                    merit*=.5+double(randomizer())/randomizer.max();
                    if(mark[a]==epoch && p==10)merit=0;
                    if(merit>best){best=merit;chosen=j;}
                }
                if(chosen<0)break;
                auto [a,b,p]=edges[chosen];
                double wa=(nodes[a].u-nodes[a].l)*p,wb=(nodes[b].u-nodes[b].l)*(10-p);
                s=double(randomizer())/randomizer.max()*(wa+wb)<wa?a:b;
            }
            for(auto it=path.rbegin();it!=path.rend();it++){
                nodes[*it].u=backup(*it,true);nodes[*it].l=backup(*it,false);
            }
            if(nodes[root].u-nodes[root].l<100000)break;
            if((int)core.size()==previous)stalled++;
            else{previous=core.size();stalled=0;}
        }
        printf("trials %d expanded %zu root %.12f %.12f\n",epoch,core.size(),double(nodes[root].l)/scale,double(nodes[root].u)/scale);fflush(stdout);
        if(stalled==5000 && begin==(int)core.size())break;
    }
}
