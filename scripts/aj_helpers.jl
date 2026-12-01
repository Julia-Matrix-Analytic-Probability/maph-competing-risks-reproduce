function readcsv(path)
    lines=readlines(path); hdr=[strip(h,['"']) for h in split(strip(lines[1]),",")]
    rows=Vector{Vector{String}}()
    for l in lines[2:end]; isempty(strip(l)) && continue; push!(rows,[strip(c,['"']) for c in split(l,",")]); end
    hdr,rows
end
col(hdr,rows,name)=[r[findfirst(==(name),hdr)] for r in rows]
function aalen_johansen(events,n,ugrid)
    ts=sort(unique([t for (t,_) in events if t>0])); S=1.0; cif=zeros(length(ts),n); running=zeros(n)
    for (idx,t) in enumerate(ts)
        Y=count(e->e[1]>=t,events); dk=[count(e->e[1]==t&&e[2]==k,events) for k in 1:n]
        if Y>0; for k in 1:n; running[k]+=S*dk[k]/Y; end; S*=(1-sum(dk)/Y); end
        cif[idx,:]=running
    end
    out=zeros(length(ugrid),n)
    for (j,u) in enumerate(ugrid); i=searchsortedlast(ts,u); out[j,:]= i==0 ? zeros(n) : cif[i,:]; end
    out
end
